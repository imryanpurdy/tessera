//! GEMV, picked bounds, and common NaN regression gates.

use std::process::Command;

use tessera_device::epilogue::{EPI_ADD, EPI_BIAS_ADD, EPI_MUL};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, Stage};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, T, lower};
use tessera_sites::Picked;
use tessera_testkit::Scratch;
use tessera_testkit::graphs::{linear, with_stage};

use super::b70_platform;
use crate::gemv::{MAX_K, gemv_shape_ok};
use crate::picked_mxfp8::picks_fit;

fn epilogue(stage: Stage, other: DType, bias: bool) -> Graph {
    let base = linear(&[Dim::bounded(Rows, 64)], 256, 256);
    let out = base.nodes[base.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    let mut other_ty = out.clone();
    other_ty.dtype = other;
    if bias {
        let mut bias_ty = out;
        bias_ty.shape = vec![256.into()].into();
        bias_ty.dtype = DType::F32;
        let g = with_stage(base, Stage::Add, Some(bias_ty));
        with_stage(g, stage, Some(other_ty))
    } else {
        with_stage(base, stage, Some(other_ty))
    }
}

fn fuses(g: &Graph, dev: &Device, mode: u32) -> bool {
    let plan = lower(g, 0, &[(Rows, 4)], dev).unwrap();
    plan.steps.iter().any(|s| {
        s.rule == "intel_gemv" && s.reads.len() > 2 && s.launches()[0].args[8].u32() == Some(mode)
    })
}

/// Checks mixed-dtype epilogues, k%8 alignment, extreme shapes, and top_k.
pub fn gemv_guards_gate() {
    let plat = b70_platform();
    let bf16 = named("bf16").unwrap();
    let dev = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(bf16).activations(bf16).outputs(bf16));
    for (stage, bias, mode) in [
        (Stage::Add, false, EPI_ADD),
        (Stage::Mul, false, EPI_MUL),
        (Stage::Add, true, EPI_BIAS_ADD),
    ] {
        assert!(fuses(
            &epilogue(stage.clone(), DType::Bf16, bias),
            &dev,
            mode
        ));
        assert!(!fuses(&epilogue(stage, DType::F32, bias), &dev, mode));
    }
    for form in ["f32", "bf16", "f16", "fp8"] {
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(named(form).unwrap()));
        let bad = lower(
            &linear(&[Dim::bounded(Rows, 64)], 10, 1024),
            0,
            &[(Rows, 1)],
            &dev,
        )
        .unwrap();
        assert!(bad.steps.iter().all(|s| s.rule != "intel_gemv"), "{form}");
        let ok = lower(
            &linear(&[Dim::bounded(Rows, 64)], 16, 1024),
            0,
            &[(Rows, 1)],
            &dev,
        )
        .unwrap();
        assert!(ok.steps.iter().any(|s| s.rule == "intel_gemv"), "{form}");
    }
    for (m, n, k) in [
        (4usize, 1usize << 31, 1usize << 31),
        (1, 1, u32::MAX as usize - 255),
    ] {
        let g = linear(&[Dim::bounded(Rows, 64)], k as u64, n as u64);
        let dev = Device::default().on(plat.clone()).pinned(Pins::all(bf16));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            lower(&g, 0, &[(Rows, m as u64)], &dev)
        }));
        if let Ok(Ok(plan)) = res {
            assert!(plan.steps.iter().all(|s| s.rule != "intel_gemv"));
        } else if res.is_err() {
            panic!("extreme shape panicked: {m}x{n}x{k}");
        }
    }
    let top_k = include_str!("../top_k.kernel");
    assert!(top_k.contains("out[(ulong)row * k + lane]"));
}

fn run_host_c(stem: &str, src: &str) {
    let dir = Scratch::new(stem);
    let (file, bin) = (dir.join("host.c"), dir.join("host"));
    std::fs::write(&file, src).expect("write host.c");
    let mut out = None;
    for cc in ["clang", "cc", "gcc"] {
        if let Ok(candidate) = Command::new(cc)
            .args(["-std=c11", "-O2", "-w", "-o"])
            .arg(&bin)
            .arg(&file)
            .arg("-lm")
            .output()
        {
            let success = candidate.status.success();
            out = Some(candidate);
            if success {
                break;
            }
        }
    }
    let out = out.expect("C compiler (clang, cc, or gcc) required");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ran = Command::new(&bin).output().expect("run");
    assert!(ran.status.success(), "status {}", ran.status);
}

/// Checks `gemv_dots.kernel` E4M3 NaN decoding on host C.
pub fn gemv_e4m3_nan_gate() {
    let dots = include_str!("../gemv_dots.kernel");
    let lut_at = dots.find("constant float E4M3_LUT").expect("LUT");
    let lut_end = dots.find("// Branchless OCP").expect("LUT end");
    let alu_at = dots.find("static inline float e4m3_alu").expect("ALU");
    let alu_end = dots.find("// Four e4m3 codes").expect("ALU end");
    let mut src = String::from(
        "#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <string.h>\n\
         #define constant const\n\
         typedef uint32_t uint; typedef uint8_t uchar;\n\
         static uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }\n\
         static float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }\n",
    );
    src.push_str(&dots[lut_at..lut_end]);
    src.push_str(&dots[alu_at..alu_end]);
    src.push_str(
        "int main(void) {\n\
         if (as_uint(e4m3_alu(0x7f)) != 0x7fc00000u) return 1;\n\
         if (as_uint(e4m3_alu(0xff)) != 0xffc00000u) return 2;\n\
         if (!isnan(E4M3_LUT[0x7f]) || !isnan(E4M3_LUT[0xff])) return 3;\n\
         if (signbit(E4M3_LUT[0x7f]) || !signbit(E4M3_LUT[0xff])) return 4;\n\
         return 0;\n}\n",
    );
    run_host_c("gemv-e4m3-nan", &src);
}

/// Verifies `picks_fit` and picked shape bounds reject overflow.
pub fn picked_bounds_gate() {
    let pick = |count, stride, offset, repeat, first| Picked {
        ids: T(0),
        count,
        stride,
        offset,
        repeat,
        first,
    };
    assert!(picks_fit(&pick(128, 2560, 0, 10, Some(128))));
    assert!(!picks_fit(&pick(128, 2560, 0, 0, Some(128))));
    assert!(!picks_fit(&pick(
        128,
        2560,
        0,
        10,
        Some(u32::MAX as usize - 3)
    )));
    assert!(!picks_fit(&pick(128, 1usize << 32, 0, 10, None)));
    assert!(!picks_fit(&pick(1usize << 32, 1, 0, 10, None)));
    assert!(gemv_shape_ok(16, 2048, 4096));
    assert!(!gemv_shape_ok(16, 1usize << 32, 4096));
    assert!(!gemv_shape_ok(16, 2048, MAX_K + 128));
    let v2 = include_str!("../gemv_mxfp8_v2.kernel");
    assert!(v2.contains("((ulong)(raw - first) * (ulong)set_stride + (ulong)offset)"));
}

/// Verifies `common.kernel` and V2 E4M3 NaN conversions.
pub fn common_nan_gate() {
    let common = include_str!("../common.kernel");
    let f2bf_at = common.find("static inline ushort f2bf").expect("f2bf");
    let bf2f_end = common.find("static inline float2 bf2_to_f2").expect("bf2f");
    let e4_at = common.find("static inline ushort e4m3_bf").expect("e4m3");
    let e4_end = common
        .find("static inline float load_f16_le")
        .expect("e4m3 end");
    let v2 = include_str!("../gemv_mxfp8_v2.kernel");
    let v2_at = v2.find("static inline float4 e4m3_u32_to_f4").expect("v2");
    let v2_end = v2.find("static inline float dot8_f4").expect("v2 end");
    let mut src = String::from(
        "#include <math.h>\n#include <stdint.h>\n#include <string.h>\n\
         typedef uint32_t uint; typedef uint16_t ushort; typedef uint8_t uchar;\n\
         static uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }\n\
         static float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }\n",
    );
    src.push_str(&common[f2bf_at..bf2f_end]);
    src.push_str(&common[e4_at..e4_end]);
    src.push_str(
        "int main(void) {\n\
         if (f2bf(as_float(0x7f800001u)) != 0x7fc0u) return 1;\n\
         if (f2bf(as_float(0x7fffffffu)) != 0x7fc0u) return 2;\n\
         if (f2bf(as_float(0xff800001u)) != 0xffc0u) return 3;\n\
         if (pack2_bf(as_float(0x7f800001u), as_float(0xff800001u)) != 0xffc07fc0u) return 4;\n\
         if (e4m3_bf(0x7fu) != 0x7fc0u || e4m3_bf(0xffu) != 0xffc0u) return 5;\n\
         if (as_uint(e4m3_f32(0x7fu)) != 0x7fc00000u) return 6;\n\
         if (as_uint(e4m3_f32(0xffu)) != 0xffc00000u) return 7;\n\
         return 0;\n}\n",
    );
    run_host_c("common-nan-gate", &src);

    let mut v2_src = String::from(
        "#include <stdint.h>\n#include <string.h>\n\
         typedef uint32_t uint; typedef uint16_t ushort; typedef _Float16 half;\n\
         typedef float float4 __attribute__((ext_vector_type(4)));\n\
         typedef short short4 __attribute__((ext_vector_type(4)));\n\
         typedef ushort ushort4 __attribute__((ext_vector_type(4)));\n\
         typedef half half4 __attribute__((ext_vector_type(4)));\n\
         static uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }\n\
         static float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }\n\
         static half4 as_half4(ushort4 u) { half4 h; memcpy(&h, &u, 8); return h; }\n\
         static ushort4 as_u4_s(short4 s) { ushort4 u; memcpy(&u, &s, 8); return u; }\n\
         static ushort4 as_u4_h(half4 h) { ushort4 u; memcpy(&u, &h, 8); return u; }\n\
         #define as_ushort4(x) _Generic((x), short4: as_u4_s, half4: as_u4_h)(x)\n\
         static half4 convert_half4(ushort4 u) {\n\
             return (half4){(half)u.x, (half)u.y, (half)u.z, (half)u.w};\n\
         }\n\
         static float4 convert_float4(half4 h) {\n\
             return (float4){(float)h.x, (float)h.y, (float)h.z, (float)h.w};\n\
         }\n\
         static ushort4 select(ushort4 a, ushort4 b, ushort4 c) {\n\
             ushort4 r;\n\
             for (int i = 0; i < 4; i++) r[i] = (c[i] & 0x8000u) ? b[i] : a[i];\n\
             return r;\n\
         }\n",
    );
    v2_src.push_str(&common[f2bf_at..bf2f_end]);
    v2_src.push_str(&v2[v2_at..v2_end]);
    v2_src.push_str(
        "int main(void) {\n\
         float4 v = e4m3_u32_to_f4(0x0138ff7fu);\n\
         if (as_uint(v.x) != 0x7fc00000u || f2bf(v.x) != 0x7fc0u) return 1;\n\
         if (as_uint(v.y) != 0xffc00000u || f2bf(v.y) != 0xffc0u) return 2;\n\
         if (v.z != 1.0f || v.w != 0.001953125f) return 3;\n\
         return 0;\n}\n",
    );
    run_host_c("v2-e4m3-nan-gate", &v2_src);
}
