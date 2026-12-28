//! Plan and compile gates of the DPAS prompt form.

use std::process::Command;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Role};
use tessera_lower::{Backend, Device, Plan, Shape, Source, lower};

use super::listed_fp8_gate::{B70, NO_TILES, compile, device, graph, site, steps};
use crate::{THREADS, tiles_slm};

/// One attention over kept rows, its output as pinned.
fn plan(rows: usize, heads: usize, context: usize, wide: DType, dev: &Device) -> Plan {
    let mut g = graph(&site(heads, context), true, wide);
    // Logits would be raised to f32.
    let outputs = g.entries.iter_mut().flat_map(|e| &mut e.outputs);
    outputs.for_each(|o| o.role = Role::Taps);
    let sizes = [(Seqs, 16), (Rows, rows as u64), (Context, context as u64)];
    lower(&g, 0, &sizes, dev).unwrap()
}

fn b70(wide: DType, paged: bool, knob: &str) -> Device {
    device(B70[0], B70[1], "fp8", wide, paged, knob)
}

/// The last step's kernel, entry, launch and group memory.
fn last(p: &Plan) -> (String, String, Shape, usize) {
    steps(p).pop().expect("a step")
}

/// Prompts of sixteen heads run on the matrix units.
pub fn tiles_plan_gate() {
    let on = b70(DType::Bf16, true, "");
    let name = "intel_listed_fp8_tiles".to_string();
    for (rows, heads, context) in [
        (65, 16, 2048),
        (128, 16, 65_536),
        (512, 16, 262_144),
        (96, 32, 131_072),
    ] {
        let want = (
            name.clone(),
            "intel_listed_fp8_tiles_paged_bf16_bf16_n1".to_string(),
            Shape::grid((rows * heads / 16, 1), THREADS),
            tiles_slm(1),
        );
        let got = last(&plan(rows, heads, context, DType::Bf16, &on));
        assert_eq!(got, want, "{rows} rows, {heads} heads, {context} keys");
    }
    // Decode, drafts and other head counts keep their forms.
    let at = |rows, heads, wide, dev: &Device| last(&plan(rows, heads, 65_536, wide, dev)).0;
    let bf16 = |rows, heads, dev: &Device| at(rows, heads, DType::Bf16, dev);
    for rows in [1, 4, 16, 64] {
        assert_eq!(bf16(rows, 16, &on), "intel_listed_fp8_merge");
    }
    assert_eq!(bf16(128, 8, &on), "intel_listed_fp8_fill");
    let off = b70(DType::Bf16, true, NO_TILES);
    assert_eq!(bf16(128, 16, &off), "intel_listed_fp8_fill");
    let wide = b70(DType::F32, true, "");
    assert_eq!(at(128, 16, DType::F32, &wide), "intel_listed_fp8_fill");
    for (backend, arch) in [("intel", "0xe20b"), ("cuda", "sm_120"), ("metal", "apple9")] {
        let other = device(backend, arch, "fp8", DType::Bf16, true, "");
        let got = bf16(128, 16, &other);
        assert!(
            !got.starts_with("intel_listed_fp8"),
            "{backend}/{arch}: {got}"
        );
    }
}

/// Compiles every entry at 128 registers, without spills.
pub fn tiles_compile_gate() {
    if Command::new("ocloc").arg("--version").output().is_err() {
        return;
    }
    for near in [1, 2] {
        for paged in [true, false] {
            let dev = b70(
                DType::Bf16,
                paged,
                &format!("intel_listed_fp8:tiles={near}"),
            );
            let p = plan(128, 16, 65_536, DType::Bf16, &dev);
            let step = p.steps.last().expect("a step");
            assert_eq!(step.kernel.name(), "intel_listed_fp8_tiles");
            let Source::Fixed { text, .. } = step.kernel.source() else {
                panic!("a generated text");
            };
            let text = text[Backend::Intel];
            let entry = step.kernel.entry().to_string();
            compile(text, &entry, tiles_slm(near));
            // The card test reads f32 outputs of the same text.
            let wide = text.replacen("#define LF_OBF 1", "#define LF_OBF 0", 1);
            assert_ne!(wide, text);
            compile(&wide, &entry, tiles_slm(near));
        }
    }
}
