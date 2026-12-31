//! GEMV alignment, mixed epilogue, overflow, E4M3 NaN, and top_k checks.

use std::process::Command;

use tessera_device::epilogue::{EPI_ADD, EPI_BIAS_ADD, EPI_MUL};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, Stage};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, lower};
use tessera_testkit::Scratch;
use tessera_testkit::graphs::{linear, with_stage};

use super::b70_platform;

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
    let dir = Scratch::new("gemv-e4m3-nan");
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
    let Some(out) = out else {
        return;
    };
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ran = Command::new(&bin).output().expect("run");
    assert!(ran.status.success(), "status {}", ran.status);
}
