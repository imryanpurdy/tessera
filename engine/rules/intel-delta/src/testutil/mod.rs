//! Shared Intel Xe2 delta test utilities, references, and host runner.

pub mod conv_tri;
pub mod fixed;
pub mod gdp_gates;
pub mod gdp_wide;
pub mod hh_decode;
pub mod hh_exact;
pub mod hh_four;
pub mod norm_gate;
pub mod one_slot;

use std::{path::Path, process::Command};

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::Bf16;
use tessera_lower::{Arg, Backend, Limits, Pick, Plan, Settings, Slot};

/// Builds a synthetic Intel Xe2 platform for `chip`.
pub(crate) fn xe2_platform(chip: &str) -> Platform {
    let limits = Limits {
        lanes: 32,
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    };
    Platform::new(Asked {
        arch: chip.into(),
        backend: "intel",
        bandwidth: 608e9,
        driver: String::new(),
        integrated: false,
        limits,
        memory: 30 << 30,
        name: format!("Intel Xe2 ({chip})"),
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

/// Extracts unsigned integers following `key` inside `.ze_info` text.
pub(crate) fn ze_fields(info: &str, key: &str) -> Vec<usize> {
    info.lines()
        .filter_map(|row| row.split_once(key))
        .filter_map(|(_, rhs)| {
            rhs.trim_start()
                .split(|ch: char| !ch.is_ascii_digit())
                .next()
                .filter(|tok| !tok.is_empty())
                .and_then(|tok| tok.parse::<usize>().ok())
        })
        .collect()
}

/// Verifies `.ze_info` register, SLM, spill, and scratch limits.
fn verify_ze_elf(bin: &Path, tag: &str, zero_slm: bool, entries: &[&str], most: usize) {
    if let Ok(elf) = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(bin)
        .output()
    {
        let info = String::from_utf8_lossy(&elf.stdout);
        let grfs = ze_fields(&info, "grf_count:");
        assert!(!grfs.is_empty(), "{tag}: missing grf_count in .ze_info");
        let slm_cap = if zero_slm { 0 } else { 65_536 };
        for &(field, cap) in &[
            ("grf_count:", most),
            ("slm_size:", slm_cap),
            ("spill_size:", 0),
            ("spill_mem_size:", 0),
        ] {
            let vals = ze_fields(&info, field);
            assert!(
                vals.iter().all(|&v| v <= cap),
                "{tag}: {field} {vals:?} exceeds {cap}"
            );
        }
        for &entry in entries {
            assert!(info.contains(entry), "{tag}: missing {entry} in .ze_info");
        }
        if !entries.is_empty() {
            let simds = ze_fields(&info, "simd_size:");
            assert!(
                !simds.is_empty() && simds.iter().all(|&s| s == 16),
                "{tag}: expected simd_size=16, got {simds:?}"
            );
        }
        assert!(
            !info.to_ascii_lowercase().contains("scratch"),
            "{tag}: scratch found in .ze_info:\n{info}"
        );
    }
    if let Ok(sec) = Command::new("readelf").args(["-S"]).arg(bin).output() {
        let txt = String::from_utf8_lossy(&sec.stdout);
        assert!(
            !txt.to_ascii_lowercase().contains("scratch"),
            "{tag}: scratch section in device binary"
        );
    }
}

/// Compiles OpenCL text for `0xe223` and enforces zero spills.
pub(crate) fn check_ze_extra(src_text: &str, tag: &str, zero_slm: bool, entries: &[&str]) {
    let base = Path::new("/tmp").join(format!("tessera-idl-ze-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let out_dir = base.join("out");
    std::fs::create_dir_all(&out_dir).expect("mkdir ze dir");
    let cl_path = base.join("k.cl");
    std::fs::write(&cl_path, src_text).expect("write cl source");
    let mut cmd = Command::new("ocloc");
    cmd.arg("compile")
        .arg("-file")
        .arg(&cl_path)
        .arg("-device")
        .arg("0xe223")
        .arg("-out_dir")
        .arg(&out_dir)
        .arg("-options")
        .arg("");
    let Ok(res) = cmd.output() else {
        let _ = std::fs::remove_dir_all(&base);
        eprintln!("ocloc unavailable, skipping ze gate for {tag}");
        return;
    };
    let log =
        String::from_utf8_lossy(&res.stdout).into_owned() + &String::from_utf8_lossy(&res.stderr);
    assert!(
        res.status.success() && !log.contains("Build failed"),
        "{tag}: ocloc failed:\n{log}"
    );
    assert!(
        !log.lines()
            .any(|l| l.contains("warning:") || l.contains("error:")),
        "{tag}: ocloc diagnostic:\n{log}"
    );
    let bin = std::fs::read_dir(&out_dir)
        .expect("list ocloc dir")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|p| p.extension().is_some_and(|e| e == "bin"))
        .unwrap_or_else(|| panic!("{tag}: missing .bin output:\n{log}"));
    let most = 128 << usize::from(src_text.contains("num-thread-per-eu 4"));
    verify_ze_elf(&bin, tag, zero_slm, entries, most);
    let _ = std::fs::remove_dir_all(&base);
}

/// Compiles OpenCL text for `0xe223` with standard limits.
pub(crate) fn check_ze_limits(src_text: &str, tag: &str) {
    check_ze_extra(src_text, tag, false, &[]);
}

/// Rounds f32 to BF16 bits via round-to-nearest-even.
pub(crate) fn f2bf(x: f32) -> u16 {
    Bf16::from(x).0
}

/// Widens BF16 bits to f32.
pub(crate) fn bf2f(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// Rounds f32 through BF16 precision.
pub(crate) fn round_bf16(x: f32) -> f32 {
    bf2f(f2bf(x))
}

/// Dimensions and options for 3-HH delta reference evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeltaRefSpec {
    pub(crate) seqs: usize,
    pub(crate) rows: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) key_width: usize,
    pub(crate) width: usize,
    pub(crate) householder: usize,
    pub(crate) scale: f32,
    pub(crate) io_flags: u8,
    pub(crate) keep_write: bool,
    pub(crate) q_norm: bool,
    pub(crate) k_norm: bool,
    pub(crate) q_eps: f32,
    pub(crate) q_scale: f32,
    pub(crate) k_eps: f32,
    pub(crate) k_scale: f32,
}

/// Input slices for exact Rust 3-HH delta reference evaluation.
pub(crate) struct DeltaRefIn<'a> {
    pub(crate) spec: DeltaRefSpec,
    pub(crate) q: &'a [f32],
    pub(crate) k: &'a [f32],
    pub(crate) v: &'a [f32],
    pub(crate) decay: &'a [f32],
    pub(crate) rate: &'a [f32],
    pub(crate) slots: &'a [u32],
    pub(crate) positions: &'a [u32],
    pub(crate) state_in: &'a [f32],
}

/// Output buffers produced by `ref_delta_hh_rows`.
#[derive(Clone, Debug)]
pub(crate) struct DeltaRefOut {
    pub(crate) out: Vec<f32>,
    pub(crate) state: Vec<f32>,
}

/// Applies optional RMS L2-norm, scale, and BF16 storage rounding.
fn norm_qk_vec(
    src: &[f32],
    in_bf16: bool,
    do_norm: bool,
    eps: f32,
    post_scale: f32,
    bf: [bool; 2],
) -> Vec<f32> {
    let mut vals: Vec<f32> = src
        .iter()
        .map(|&v| if in_bf16 { round_bf16(v) } else { v })
        .collect();
    if do_norm {
        let mean_sq: f32 = vals.iter().map(|&v| v * v).sum::<f32>() / (vals.len() as f32);
        let inv = 1.0f32 / (mean_sq + eps).sqrt();
        for v in &mut vals {
            let mut x = *v * inv;
            if bf[0] {
                x = round_bf16(x);
            }
            if post_scale != 1.0 || bf[1] {
                x *= post_scale;
                if bf[1] {
                    x = round_bf16(x);
                }
            }
            *v = x;
        }
    }
    vals
}

/// Exact Rust f32 reference for ragged multi-Householder delta rows.
pub(crate) fn ref_delta_hh_rows(inp: &DeltaRefIn<'_>) -> DeltaRefOut {
    ref_delta_bf(inp, [false; 4])
}

/// Multi-Householder delta reference with peeled Q/K BF16 flags.
pub(crate) fn ref_delta_bf(inp: &DeltaRefIn<'_>, qk_bf: [bool; 4]) -> DeltaRefOut {
    let sp = inp.spec;
    let is_bf = |bit: u8| ((sp.io_flags >> bit) & 1) != 0;
    let cvt = |v: f32, bit: u8| if is_bf(bit) { round_bf16(v) } else { v };
    let (hh, dk, dv) = (sp.householder, sp.key_width, sp.width);
    let mut state = inp.state_in.to_vec();
    let mut out = vec![0.0f32; sp.rows * sp.heads * dv];
    let mut prev_pos: Vec<Option<u32>> = vec![None; sp.seqs];
    let mut last_out = vec![0.0f32; sp.seqs * sp.heads * dv];

    for r in 0..sp.rows {
        let (s, pos) = (inp.slots[r] as usize, inp.positions[r]);
        if s >= sp.seqs {
            continue;
        }
        let is_dup = prev_pos[s] == Some(pos);
        prev_pos[s] = Some(pos);
        for h in 0..sp.heads {
            let st_base = (s * sp.heads + h) * dk * dv;
            let out_base = (r * sp.heads + h) * dv;
            let last_base = (s * sp.heads + h) * dv;
            if is_dup {
                for j in 0..dv {
                    out[out_base + j] = cvt(last_out[last_base + j], 5);
                }
                continue;
            }
            if pos == 0 {
                for x in &mut state[st_base..st_base + dk * dv] {
                    *x = 0.0;
                }
            }
            let kh = h / (sp.heads / sp.kv_heads);
            let q_off = (r * sp.kv_heads + kh) * dk;
            let qv = norm_qk_vec(
                &inp.q[q_off..q_off + dk],
                is_bf(0),
                sp.q_norm,
                sp.q_eps,
                sp.q_scale,
                [qk_bf[0], qk_bf[1]],
            );
            let row_h = r * sp.heads + h;
            // As the kernels: a slow fade adds its loss.
            let g = cvt(inp.decay[row_h], 3);
            for x in &mut state[st_base..st_base + dk * dv] {
                *x = match g {
                    -0.6875..=0.0 => x.mul_add(g.exp_m1(), *x),
                    _ => *x * g.exp(),
                };
            }
            for m in 0..hh {
                let k_off = ((r * sp.kv_heads + kh) * hh + m) * dk;
                let kv = norm_qk_vec(
                    &inp.k[k_off..k_off + dk],
                    is_bf(1),
                    sp.k_norm,
                    sp.k_eps,
                    sp.k_scale,
                    [qk_bf[2], qk_bf[3]],
                );
                let v_off = (row_h * hh + m) * dv;
                let beta = cvt(inp.rate[row_h * hh + m], 4);
                for j in 0..dv {
                    let mut seen = 0.0f32;
                    for i in 0..dk {
                        seen += state[st_base + i * dv + j] * kv[i];
                    }
                    let chg = (cvt(inp.v[v_off + j], 2) - seen) * beta;
                    for i in 0..dk {
                        state[st_base + i * dv + j] += kv[i] * chg;
                    }
                }
            }
            for j in 0..dv {
                let mut acc = 0.0f32;
                for i in 0..dk {
                    acc += state[st_base + i * dv + j] * qv[i];
                }
                let y = acc * sp.scale;
                last_out[last_base + j] = y;
                out[out_base + j] = cvt(y, 5);
            }
        }
    }
    let final_state = if sp.keep_write {
        state
    } else {
        inp.state_in.to_vec()
    };
    DeltaRefOut {
        out,
        state: final_state,
    }
}

/// Configuration for GDP fused decay + beta reference evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GdpGateSpec {
    pub(crate) rows: usize,
    pub(crate) k: usize,
    pub(crate) n_decay: usize,
    pub(crate) n_beta: usize,
    pub(crate) decay_lower: Option<f32>,
    pub(crate) x_bf16: bool,
    pub(crate) bias_bf16: bool,
    pub(crate) a_bf16: bool,
    pub(crate) decay_bf16: bool,
    pub(crate) beta_bf16: bool,
}

/// Input slices for `ref_gdp_decay_beta`.
pub(crate) struct GdpGateIn<'a> {
    pub(crate) spec: GdpGateSpec,
    pub(crate) x: &'a [f32],
    pub(crate) w_decay: &'a [f32],
    pub(crate) dt_bias: &'a [f32],
    pub(crate) a_log: &'a [f32],
    pub(crate) w_beta: &'a [f32],
}

/// Output buffers produced by `ref_gdp_decay_beta`.
#[derive(Clone, Debug)]
pub(crate) struct GdpGateOut {
    pub(crate) decay: Vec<f32>,
    pub(crate) beta: Vec<f32>,
}

/// Exact Rust f32 reference for GDP decay and beta gates.
pub(crate) fn ref_gdp_decay_beta(inp: &GdpGateIn<'_>) -> GdpGateOut {
    ref_gdp_flags(inp, 0)
}

/// Exact Rust GDP reference supporting all 14 BF16 intermediate flags.
pub(crate) fn ref_gdp_flags(inp: &GdpGateIn<'_>, extra_flags: u32) -> GdpGateOut {
    let sp = inp.spec;
    let rnd = |v: f32, bit: u32| {
        if ((extra_flags >> bit) & 1) != 0 {
            round_bf16(v)
        } else {
            v
        }
    };
    let mut decay = vec![0.0f32; sp.rows * sp.n_decay];
    let mut beta = vec![0.0f32; sp.rows * sp.n_beta];
    for r in 0..sp.rows {
        let xr = &inp.x[r * sp.k..(r + 1) * sp.k];
        for c in 0..sp.n_decay {
            let wr = &inp.w_decay[c * sp.k..(c + 1) * sp.k];
            let mut acc = 0.0f32;
            for j in 0..sp.k {
                let xv = if sp.x_bf16 { round_bf16(xr[j]) } else { xr[j] };
                acc += xv * round_bf16(wr[j]);
            }
            let v = rnd(acc, 5);
            let b = if sp.bias_bf16 {
                round_bf16(inp.dt_bias[c])
            } else {
                inp.dt_bias[c]
            };
            let z = rnd(v + b, 6);
            let sp_val = rnd(z.max(0.0) + (-z.abs()).exp().ln_1p(), 7);
            let al = if sp.a_bf16 {
                round_bf16(inp.a_log[c])
            } else {
                inp.a_log[c]
            };
            let an = rnd(-al.exp(), 8);
            let mut d = sp_val * an;
            if let Some(lb) = sp.decay_lower {
                d = rnd(d, 11);
                d = rnd(d - lb, 12);
                d = rnd(d.max(0.0), 13);
                d += lb;
            }
            decay[r * sp.n_decay + c] = if sp.decay_bf16 { round_bf16(d) } else { d };
        }
        for c in 0..sp.n_beta {
            let wr = &inp.w_beta[c * sp.k..(c + 1) * sp.k];
            let mut acc = 0.0f32;
            for j in 0..sp.k {
                let xv = if sp.x_bf16 { round_bf16(xr[j]) } else { xr[j] };
                acc += xv * round_bf16(wr[j]);
            }
            let v = rnd(acc, 9);
            let s = 1.0f32 / (1.0f32 + (-v).exp());
            beta[r * sp.n_beta + c] = if sp.beta_bf16 { round_bf16(s) } else { s };
        }
    }
    GdpGateOut { decay, beta }
}

/// OpenCL C shim declarations including DPAS for host compilation.
pub(crate) const CL_SHIM: &str = r#"
#define IDL_OV __attribute__((overloadable))
#ifndef CLK_LOCAL_MEM_FENCE
#define CLK_LOCAL_MEM_FENCE 1u
#endif
extern uint idl_host_gid(uint dim);
extern uint idl_host_lid(void);
extern uint idl_host_lsz(void);
extern uint idl_host_sg(void);
extern uint idl_host_lane(void);
extern float idl_host_sg_sum(float v);
extern float idl_host_sg_max(float v);
extern float idl_host_sg_shfl_f(float v, uint l);
extern uint idl_host_sg_shfl_u(uint v, uint l);
extern void idl_host_sg_bar(void);
extern void idl_host_bar(uint f);
extern uint8 idl_host_blk8(const uint *p);
extern void idl_host_blk_us8(const ushort *p, ushort *out);
extern void idl_host_dpas(const ushort *a, const uint *b, const float *c, float *out);
extern float idl_host_expf(float x);
extern float idl_host_logf(float x);
extern float idl_host_log1pf(float x);
extern float idl_host_tanhf(float x);
extern float idl_host_sqrtf(float x);
extern float idl_host_fmaf(float a, float b, float c);
extern int idl_host_isfinite(float x);
extern int idl_host_isnan(float x);
static inline uint get_group_id(uint d) { return idl_host_gid(d); }
static inline uint get_local_id(uint d) { (void)d; return idl_host_lid(); }
static inline uint get_local_size(uint d) { (void)d; return idl_host_lsz(); }
static inline uint get_global_id(uint d) { return idl_host_gid(d) * idl_host_lsz() + idl_host_lid(); }
static inline uint get_sub_group_id(void) { return idl_host_sg(); }
static inline uint get_sub_group_local_id(void) { return idl_host_lane(); }
static inline float sub_group_reduce_add(float v) { return idl_host_sg_sum(v); }
static inline float sub_group_reduce_max(float v) { return idl_host_sg_max(v); }
static inline IDL_OV float sub_group_shuffle(float v, uint l) { return idl_host_sg_shfl_f(v, l); }
static inline IDL_OV uint sub_group_shuffle(uint v, uint l) { return idl_host_sg_shfl_u(v, l); }
static inline IDL_OV float sub_group_broadcast(float v, uint l) { return idl_host_sg_shfl_f(v, l); }
static inline IDL_OV uint sub_group_broadcast(uint v, uint l) { return idl_host_sg_shfl_u(v, l); }
static inline void sub_group_barrier(uint f) { (void)f; idl_host_sg_bar(); }
static inline void barrier(uint f) { idl_host_bar(f); }
static inline uint8 intel_sub_group_block_read8(const uint *p) { return idl_host_blk8(p); }
static inline uint intel_sub_group_block_read(const uint *p) { return p[idl_host_lane()]; }
static inline void intel_sub_group_block_write(uint *p, uint v) { p[idl_host_lane()] = v; }
static inline void intel_sub_group_block_write8(uint *p, uint8 v) {
    p += idl_host_lane();
    p[0] = v.s0; p[16] = v.s1; p[32] = v.s2; p[48] = v.s3;
    p[64] = v.s4; p[80] = v.s5; p[96] = v.s6; p[112] = v.s7;
}
static inline void intel_sub_group_block_prefetch_ui(const uint *p) { (void)p; }
static inline void intel_sub_group_block_prefetch_ui8(const uint *p) { (void)p; }
static inline ushort8 intel_sub_group_block_read_us8(const ushort *p) {
    ushort tmp[8];
    idl_host_blk_us8(p, tmp);
    return (ushort8)(tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7]);
}
static inline float8 intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8 c) {
    ushort au[8] = {(ushort)a.s0, (ushort)a.s1, (ushort)a.s2, (ushort)a.s3,
                    (ushort)a.s4, (ushort)a.s5, (ushort)a.s6, (ushort)a.s7};
    uint bu[8] = {(uint)b.s0, (uint)b.s1, (uint)b.s2, (uint)b.s3,
                  (uint)b.s4, (uint)b.s5, (uint)b.s6, (uint)b.s7};
    float cf[8] = {c.s0, c.s1, c.s2, c.s3, c.s4, c.s5, c.s6, c.s7};
    float of[8];
    idl_host_dpas(au, bu, cf, of);
    return (float8)(of[0], of[1], of[2], of[3], of[4], of[5], of[6], of[7]);
}
static inline float exp(float x) { return idl_host_expf(x); }
static inline float log(float x) { return idl_host_logf(x); }
static inline float log1p(float x) { return idl_host_log1pf(x); }
static inline float tanh(float x) { return idl_host_tanhf(x); }
static inline float sqrt(float x) { return idl_host_sqrtf(x); }
static inline float rsqrt(float x) { return 1.0f / idl_host_sqrtf(x); }
static inline float fma(float a, float b, float c) { return idl_host_fmaf(a, b, c); }
static inline float dot(float4 a, float4 b) {
    return a.s0 * b.s0 + a.s1 * b.s1 + a.s2 * b.s2 + a.s3 * b.s3;
}
static inline float fabs(float x) { return x < 0.0f ? -x : x; }
static inline float fmax(float a, float b) { return a > b ? a : b; }
static inline float fmin(float a, float b) { return a < b ? a : b; }
static inline uint min(uint a, uint b) { return a < b ? a : b; }
static inline uint max(uint a, uint b) { return a > b ? a : b; }
static inline int isfinite(float x) { return idl_host_isfinite(x); }
static inline int isnan(float x) { return idl_host_isnan(x); }
static inline IDL_OV float4 vload4(size_t o, const float *p) {
    size_t i = o * 4;
    return (float4)(p[i], p[i + 1], p[i + 2], p[i + 3]);
}
static inline IDL_OV ushort4 vload4(size_t o, const ushort *p) {
    size_t i = o * 4;
    return (ushort4)(p[i], p[i + 1], p[i + 2], p[i + 3]);
}
static inline IDL_OV uint4 vload4(size_t o, const uint *p) {
    return (uint4)(p[o * 4], p[o * 4 + 1], p[o * 4 + 2], p[o * 4 + 3]);
}
static inline IDL_OV uint8 vload8(size_t o, const uint *p) {
    return (uint8)(vload4(o * 2, p), vload4(o * 2 + 1, p));
}
static inline IDL_OV ushort8 vload8(size_t o, const ushort *p) {
    size_t i = o * 8;
    return (ushort8)(p[i], p[i+1], p[i+2], p[i+3], p[i+4], p[i+5], p[i+6], p[i+7]);
}
static inline IDL_OV void vstore4(float4 v, size_t o, float *p) {
    size_t i = o * 4;
    p[i] = v.s0; p[i + 1] = v.s1; p[i + 2] = v.s2; p[i + 3] = v.s3;
}
static inline IDL_OV void vstore4(ushort4 v, size_t o, ushort *p) {
    size_t i = o * 4;
    p[i] = v.s0; p[i + 1] = v.s1; p[i + 2] = v.s2; p[i + 3] = v.s3;
}
#define __attribute__(x)
"#;

/// Cooperative C runtime executing SIMD16 + DPAS kernels on CPU.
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
typedef uint32_t idl_u8v __attribute__((ext_vector_type(8)));
#define IDL_MAX_T 512
#define IDL_STACK 24576
static ucontext_t idl_ctx[IDL_MAX_T];
static jmp_buf idl_sched, idl_jb[IDL_MAX_T];
static int idl_new[IDL_MAX_T], idl_st[IDL_MAX_T];
static int idl_ftog[IDL_MAX_T], idl_utog[IDL_MAX_T], idl_dtog[IDL_MAX_T];
static char idl_stk[IDL_MAX_T][IDL_STACK];
static uint idl_tid, idl_lsz, idl_gx, idl_gy;
static float idl_sg_f[32][2][16];
static uint idl_sg_u[32][2][16];
static ushort idl_sg_a[32][2][16][8];
static void (*idl_fn)(void);
static float idl_bf2f_h(ushort h) {
    uint bits = (uint)h << 16u;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static void idl_yield(void) {
    if (!_setjmp(idl_jb[idl_tid])) _longjmp(idl_sched, 1);
}
static void idl_enter(int t) {
    if (_setjmp(idl_sched)) return;
    if (idl_new[t]) { idl_new[t] = 0; setcontext(&idl_ctx[t]); }
    _longjmp(idl_jb[t], 1);
}
uint idl_host_gid(uint d) { return d == 0u ? idl_gx : idl_gy; }
uint idl_host_lid(void) { return idl_tid; }
uint idl_host_lsz(void) { return idl_lsz; }
uint idl_host_sg(void) { return idl_tid >> 4u; }
uint idl_host_lane(void) { return idl_tid & 15u; }
float idl_host_sg_sum(float v) {
    uint s = idl_tid >> 4u, l = idl_tid & 15u;
    int bk = idl_ftog[idl_tid];
    idl_ftog[idl_tid] = bk ^ 1;
    idl_sg_f[s][bk][l] = v;
    idl_st[idl_tid] = 1;
    idl_yield();
    float t[16], sum = 0.0f;
    memcpy(t, idl_sg_f[s][bk], sizeof(t));
#ifdef IDL_CARD_SUM /* Xe2 adds lanes eight apart first. */
    for (int w = 8; w > 0; w >>= 1) for (int i = 0; i < w; i++) t[i] += t[i + w];
    return t[0];
#endif
    for (int i = 0; i < 16; i++) sum += t[i];
    return sum;
}
float idl_host_sg_max(float v) {
    uint s = idl_tid >> 4u, l = idl_tid & 15u;
    int bk = idl_ftog[idl_tid];
    idl_ftog[idl_tid] = bk ^ 1;
    idl_sg_f[s][bk][l] = v;
    idl_st[idl_tid] = 1;
    idl_yield();
    float mx = idl_sg_f[s][bk][0];
    for (int i = 1; i < 16; i++) if (idl_sg_f[s][bk][i] > mx) mx = idl_sg_f[s][bk][i];
    return mx;
}
float idl_host_sg_shfl_f(float v, uint idx) {
    uint s = idl_tid >> 4u, l = idl_tid & 15u;
    int bk = idl_ftog[idl_tid];
    idl_ftog[idl_tid] = bk ^ 1;
    idl_sg_f[s][bk][l] = v;
    idl_st[idl_tid] = 1;
    idl_yield();
    return idl_sg_f[s][bk][idx & 15u];
}
uint idl_host_sg_shfl_u(uint v, uint idx) {
    uint s = idl_tid >> 4u, l = idl_tid & 15u;
    int bk = idl_utog[idl_tid];
    idl_utog[idl_tid] = bk ^ 1;
    idl_sg_u[s][bk][l] = v;
    idl_st[idl_tid] = 1;
    idl_yield();
    return idl_sg_u[s][bk][idx & 15u];
}
void idl_host_sg_bar(void) { idl_st[idl_tid] = 1; idl_yield(); }
void idl_host_bar(uint f) { (void)f; idl_st[idl_tid] = 2; idl_yield(); }
idl_u8v idl_host_blk8(const uint *p) {
    uint l = idl_tid & 15u;
    return (idl_u8v){p[l], p[16+l], p[32+l], p[48+l], p[64+l], p[80+l], p[96+l], p[112+l]};
}
void idl_host_blk_us8(const ushort *p, ushort *out) {
    uint l = idl_tid & 15u;
    for (int i = 0; i < 8; i++) out[i] = p[i * 16 + l];
}
void idl_host_dpas(const ushort *a, const uint *b, const float *c, float *out) {
    uint s = idl_tid >> 4u, l = idl_tid & 15u;
    int bk = idl_dtog[idl_tid];
    idl_dtog[idl_tid] = bk ^ 1;
    for (int r = 0; r < 8; r++) idl_sg_a[s][bk][l][r] = a[r];
    idl_st[idl_tid] = 1;
    idl_yield();
    for (int r = 0; r < 8; r++) {
        float acc = c[r];
        for (int p = 0; p < 8; p++) {
            float b0 = idl_bf2f_h((ushort)(b[p] & 0xffffu));
            float b1 = idl_bf2f_h((ushort)(b[p] >> 16u));
            acc += idl_bf2f_h(idl_sg_a[s][bk][2 * p][r]) * b0
                 + idl_bf2f_h(idl_sg_a[s][bk][2 * p + 1][r]) * b1;
        }
        out[r] = acc;
    }
}
float idl_host_expf(float x) { return expf(x); }
float idl_host_logf(float x) { return logf(x); }
float idl_host_log1pf(float x) { return log1pf(x); }
float idl_host_tanhf(float x) { return tanhf(x); }
float idl_host_sqrtf(float x) { return sqrtf(x); }
float idl_host_fmaf(float a, float b, float c) { return fmaf(a, b, c); }
int idl_host_isfinite(float x) { return isfinite(x) ? 1 : 0; }
int idl_host_isnan(float x) { return isnan(x) ? 1 : 0; }
static void idl_tramp(void) {
    idl_fn();
    idl_st[idl_tid] = 3;
    _longjmp(idl_sched, 1);
}
static void idl_init_wg(int nt) {
    memset(idl_st, 0, sizeof(idl_st));
    memset(idl_ftog, 0, sizeof(idl_ftog));
    memset(idl_utog, 0, sizeof(idl_utog));
    memset(idl_dtog, 0, sizeof(idl_dtog));
    for (int t = 0; t < nt; t++) {
        getcontext(&idl_ctx[t]);
        idl_ctx[t].uc_stack.ss_sp = idl_stk[t];
        idl_ctx[t].uc_stack.ss_size = IDL_STACK;
        idl_ctx[t].uc_link = NULL;
        makecontext(&idl_ctx[t], idl_tramp, 0);
        idl_new[t] = 1;
    }
}
static void idl_exec_wg(int nt) {
    while (1) {
        int mask = 0;
        for (int t = 0; t < nt; t++) {
            if (idl_st[t] == 0) { idl_tid = (uint)t; idl_enter(t); mask |= 1; }
        }
        if (mask & 1) continue;
        for (int t = 0; t < nt; t++) mask |= (1 << idl_st[t]);
        if ((mask & 0x7) == 0) return;
        int wake = (mask & 2) ? 1 : ((mask & 4) ? 2 : 0);
        if (!wake) exit(2);
        for (int t = 0; t < nt; t++) if (idl_st[t] == wake) idl_st[t] = 0;
    }
}
static void run_grid(uint g0, uint g1, int nt, void (*fn)(void)) {
    idl_fn = fn;
    idl_lsz = (uint)nt;
    for (uint y = 0; y < g1; y++) {
        for (uint x = 0; x < g0; x++) {
            idl_gx = x;
            idl_gy = y;
            idl_init_wg(nt);
            idl_exec_wg(nt);
        }
    }
}
"#;

/// Invokes clang with `args` and panics on failure.
fn invoke_clang(args: &[&std::ffi::OsStr], label: &str) {
    let out = Command::new("clang")
        .args(args)
        .output()
        .expect("spawn clang");
    if !out.status.success() {
        panic!("{label} failed:\n{}", String::from_utf8_lossy(&out.stderr));
    }
}

/// Compiles one OpenCL unit to a host object file.
fn compile_cl_obj(dir: &Path, stem: &str, body: &str, tag: &str) -> std::path::PathBuf {
    use std::ffi::OsStr;
    let (cl, ll, obj) = (
        dir.join(format!("{stem}.cl")),
        dir.join(format!("{stem}.ll")),
        dir.join(format!("{stem}.o")),
    );
    std::fs::write(&cl, body).expect("write cl");
    let front_args: [&OsStr; 11] = [
        OsStr::new("-x"),
        OsStr::new("cl"),
        OsStr::new("-cl-std=CL2.0"),
        OsStr::new("-S"),
        OsStr::new("-emit-llvm"),
        OsStr::new("-O2"),
        OsStr::new("-fno-fast-math"),
        OsStr::new("-ffp-contract=off"),
        cl.as_os_str(),
        OsStr::new("-o"),
        ll.as_os_str(),
    ];
    invoke_clang(&front_args, &format!("{tag}: clang {stem}.cl"));
    let rewritten = std::fs::read_to_string(&ll)
        .expect("read ll")
        .replace("spir_kernel ", "");
    std::fs::write(&ll, rewritten).expect("write ll");
    let obj_args: [&OsStr; 7] = [
        OsStr::new("-O2"),
        OsStr::new("-fno-fast-math"),
        OsStr::new("-ffp-contract=off"),
        OsStr::new("-c"),
        ll.as_os_str(),
        OsStr::new("-o"),
        obj.as_os_str(),
    ];
    invoke_clang(&obj_args, &format!("{tag}: clang {stem}.ll"));
    obj
}

/// Compiles OpenCL units with clang and executes the C driver.
pub(crate) fn run_host_cl(tag: &str, units: &[(&str, String)], driver_src: &str) {
    if Command::new("clang").arg("--version").output().is_err() {
        eprintln!("clang unavailable, skipping host parity {tag}");
        return;
    }
    let dir = Path::new("/tmp").join(format!("tessera-idl-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir host temp");
    let objs: Vec<_> = units
        .iter()
        .map(|(stem, body)| compile_cl_obj(&dir, stem, body, tag))
        .collect();
    let (drv, bin) = (dir.join("driver.c"), dir.join("runner"));
    std::fs::write(&drv, driver_src).expect("write driver");
    let mut link = Command::new("clang");
    link.args(["-O2", "-fno-fast-math", "-ffp-contract=off"])
        .arg(&drv)
        .args(&objs)
        .args(["-lm", "-o"])
        .arg(&bin);
    let lnk = link.output().expect("link host driver");
    assert!(
        lnk.status.success(),
        "{tag}: link failed:\n{}",
        String::from_utf8_lossy(&lnk.stderr)
    );
    let run = Command::new(&bin).output().expect("run host bin");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run.status.success(),
        "{tag}: host parity failed:\n{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

/// Row counts checked for odd and even lowering invariance.
pub(crate) const INVAR_ROWS: [u64; 14] = [1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 32, 33, 41, 64];

/// Row counts run in hardware card parity and timing checks.
pub const CARD_ROWS: [usize; 7] = [1, 2, 3, 4, 5, 8, 16];

/// Settings targeting the Intel GPU backend.
pub fn intel_settings() -> Settings {
    Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    }
}

/// Deterministic pseudo-random vector in `[-scale, scale]`.
pub(crate) fn gen_vec(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let mut z = (i as u64)
                .wrapping_add(seed)
                .wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let frac = (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / 8_388_608.0) - 1.0;
            frac * scale
        })
        .collect()
}

/// True when `slot` stays intact through the end of `plan`.
pub(crate) fn slot_readable(plan: &Plan, slot: Slot) -> bool {
    let end = |s: &Slot| s.offset + s.bytes();
    let after = plan
        .steps
        .iter()
        .skip_while(|s| s.write != slot && !s.also.contains(&slot))
        .skip(1);
    let mut writes = after.flat_map(|s| s.also.iter().chain([&s.write]));
    writes.all(|w| w.buffer != slot.buffer || end(w) <= slot.offset || end(&slot) <= w.offset)
}

/// Captures lowering signature for `rule`, masking the `rows` scalar.
pub(crate) fn step_sig(
    plan: &Plan,
    rule: &str,
    keep_entry: bool,
    rows_arg: Option<(usize, u32)>,
) -> String {
    let step = plan
        .steps
        .iter()
        .find(|s| s.rule == rule)
        .unwrap_or_else(|| {
            let rs: Vec<&str> = plan.steps.iter().map(|s| s.rule).collect();
            panic!("missing rule {rule} in {rs:?}");
        });
    let entry = if keep_entry {
        step.kernel.entry().to_string()
    } else {
        String::from("*")
    };
    let ins: Vec<&str> = step.reads.iter().map(|r| r.form.name()).collect();
    let mut outs = vec![step.write.form.name()];
    outs.extend(step.also.iter().map(|a| a.form.name()));
    let mut scalars: Vec<String> = step
        .launches()
        .first()
        .into_iter()
        .flat_map(|l| l.args.iter())
        .filter_map(|a| match a {
            Arg::Value(v) => Some(format!("{v:02x?}")),
            _ => None,
        })
        .collect();
    if let Some((idx, rows)) = rows_arg
        && let Some(slot) = scalars.get_mut(idx)
    {
        let want = format!("{:02x?}", rows.to_le_bytes());
        if *slot == want {
            *slot = String::from("ROWS");
        }
    }
    format!(
        "{rule}:{entry}:c={}:in={ins:?}:out={outs:?}:s={scalars:?}",
        step.covers.len()
    )
}

/// Prints GPU launch latency and bandwidth from `Run::repeat`.
pub fn report_card(tag: &str, bytes: usize, secs: f64) {
    let us = secs * 1e6;
    let gbs = if us > 0.0 {
        (bytes as f64) / (us * 1e3)
    } else {
        0.0
    };
    println!("{tag}: {us:.2} us/launch, {gbs:.2} GB/s, PASS");
}
