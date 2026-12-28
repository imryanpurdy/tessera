//! Host parity, lowering, and `ocloc` gates for `intel_clamped_relu2`.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Row,
    Stage, TensorType,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, lower};

use crate::clamped_relu2::{CR2_ENTRY, CR2_KERNEL, CR2_THREADS, cr2_source};
use crate::common::{COMMON_KERNEL, KERNELS_KILL, io_defs, kernels_allowed};
use crate::testutil::{
    CL_SHIM, ClampedSpec, HOST_RT, b70_platform, bf2f, check_ze_limits, f2bf, other_platform,
    ref_clamped_relu2, run_host_cl, ze_fields,
};

/// Builds a clamped squared-ReLU graph with width `cols` and `cap`.
fn cr2_graph(cols: u64, cap: f32) -> Graph {
    let ty = TensorType::new(vec![DimExpr::from(Rows), DimExpr::Const(cols)], DType::F32);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let mut add = |op: Op, args: Vec<NodeId>| {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty: ty.clone(),
            numerics: None,
        });
        id
    };
    let x = add(Op::Input { entry: 0, port: 0 }, vec![]);
    let s0 = add(Op::Row(Row(vec![Stage::Scale(cap.recip())])), vec![x]);
    let th = add(Op::Row(Row(vec![Stage::Act(Act::Tanh)])), vec![s0]);
    let s1 = add(Op::Row(Row(vec![Stage::Scale(cap)])), vec![th]);
    let rl = add(Op::Row(Row(vec![Stage::Act(Act::Relu)])), vec![s1]);
    let y = add(Op::Row(Row(vec![Stage::Mul])), vec![rl, rl]);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Logits,
            ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: y,
        }],
    });
    g
}

/// Lowers `g` on `dev` and returns planned kernel names.
fn plan_names(g: &Graph, rows: u64, dev: &Device) -> Vec<String> {
    let plan = lower(g, 0, &[(Rows, rows)], dev).expect("lower graph");
    plan.steps
        .iter()
        .map(|s| s.kernel.name().to_string())
        .collect()
}

/// Verifies `0xe223` selects `intel_clamped_relu2` and fallbacks stay off.
pub fn cr2_lowering_gate() {
    let g_dense = cr2_graph(3072, 16.0);
    let g_shared = cr2_graph(1024, 16.0);
    let g_odd = cr2_graph(131, 16.0);

    for (g, rows, bf16) in [
        (&g_dense, 1u64, true),
        (&g_dense, 16, false),
        (&g_shared, 4, true),
        (&g_shared, 64, true),
        (&g_odd, 5, true),
    ] {
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let pins = Pins::default().activations(form).outputs(form);
        let dev = Device::default().on(b70_platform()).pinned(pins.clone());
        let names = plan_names(g, rows, &dev);
        assert!(
            names.iter().any(|n| n == CR2_ENTRY),
            "b70 rows={rows} bf16={bf16} missed {CR2_ENTRY}: {names:?}"
        );

        // Non-B70 chip stays on generic fallback.
        let other = Device::default().on(other_platform()).pinned(pins.clone());
        let onames = plan_names(g, rows, &other);
        assert!(
            !onames.iter().any(|n| n == CR2_ENTRY),
            "non-b70 selected {CR2_ENTRY}: {onames:?}"
        );

        // Knob on=0 restores generic fallback.
        let mut off = Device::default().on(b70_platform()).pinned(pins);
        off.knobs.parse("intel_clamped_relu2:on=0").expect("knob");
        let off_names = plan_names(g, rows, &off);
        assert!(
            !off_names.iter().any(|n| n == CR2_ENTRY),
            "on=0 selected {CR2_ENTRY}: {off_names:?}"
        );
    }

    // Spawn child process with kill switch to avoid env races.
    let mut cmd = Command::new(std::env::current_exe().expect("test binary"));
    cmd.env(KERNELS_KILL, "1")
        .args(["--exact", "cr2_kill_probe", "--nocapture"]);
    let res = cmd.output().expect("run kill probe");
    if !res.status.success() {
        panic!(
            "kill probe failed:\n{}{}",
            String::from_utf8_lossy(&res.stdout),
            String::from_utf8_lossy(&res.stderr)
        );
    }
}

/// Child-process probe asserting `TESSERA_DISABLE_INTEL_KERNELS=1` disables rule.
pub fn cr2_kill_probe() {
    if kernels_allowed() {
        return;
    }
    let g = cr2_graph(3072, 16.0);
    let pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    let dev = Device::default().on(b70_platform()).pinned(pins);
    let names = plan_names(&g, 1, &dev);
    assert!(
        !names.iter().any(|n| n == CR2_ENTRY),
        "kill switch failed to disable {CR2_ENTRY}: {names:?}"
    );
}

/// Compiles all four variants for `0xe223` with zero spills.
pub fn cr2_ze_gate() {
    for x_bf in [false, true] {
        for y_bf in [false, true] {
            let tag = format!("cr2-x{}-y{}", u8::from(x_bf), u8::from(y_bf));
            check_ze_limits(cr2_source(x_bf, y_bf), &tag);
        }
    }
    // Verify SLM is strictly zero on the primary BF16/BF16 entry.
    let dir = Path::new("/tmp").join(format!("tessera-ik-cr2-slm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("temp dir");
    let cl = dir.join("cr2.cl");
    std::fs::write(&cl, cr2_source(true, true)).expect("write kernel");
    let Ok(run) = Command::new("ocloc")
        .args(["compile", "-file"])
        .arg(&cl)
        .args(["-device", "0xe223", "-out_dir"])
        .arg(&out)
        .args(["-options", ""])
        .output()
    else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    assert!(run.status.success(), "ocloc failed");
    let bin = std::fs::read_dir(&out)
        .expect("out dir")
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "bin"))
        .expect("bin file");
    if let Ok(elf) = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(&bin)
        .output()
    {
        let info = String::from_utf8_lossy(&elf.stdout);
        assert!(info.contains(CR2_ENTRY), "missing {CR2_ENTRY} in .ze_info");
        let slms = ze_fields(&info, "slm_size:");
        assert!(
            slms.iter().all(|&s| s == 0),
            "expected slm_size=0, got {slms:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One host-C parity test vector for `intel_clamped_relu2`.
struct Cr2Case {
    name: String,
    variant: usize,
    spec: ClampedSpec,
    input: Vec<f32>,
}

/// Variant metadata `(tag, x_bf16, y_bf16)`.
const VARIANTS: [(&str, bool, bool); 4] = [
    ("ff", false, false),
    ("fb", false, true),
    ("bf", true, false),
    ("bb", true, true),
];

/// Builds deterministic inputs spanning negative, zero, small, and saturation.
fn gen_inputs(len: usize, seed: u64) -> Vec<f32> {
    let edges: [f32; 16] = [
        -200.0, -64.0, -50.5, -16.0, -1.0, -1e-4, -0.0, 0.0, 1e-4, 0.25, 1.0, 4.0, 15.9, 50.5,
        64.0, 200.0,
    ];
    let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if i < edges.len() {
            out.push(edges[i]);
        } else {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u - 0.5) * 140.0);
        }
    }
    out
}

/// Compiles four OpenCL variants and runs cases on CPU.
fn exec_cases(tag: &str, cases: &[Cr2Case]) -> Vec<Vec<u32>> {
    let out_path = Path::new("/tmp").join(format!("tessera-ik-{tag}-{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&out_path);

    let mut units = Vec::with_capacity(VARIANTS.len());
    for &(vtag, x_bf, y_bf) in &VARIANTS {
        let mut head = format!("#define intel_clamped_relu2 cr2_{vtag}\n");
        head.push_str(&io_defs(x_bf, y_bf));
        let unit = format!("{head}{CL_SHIM}{COMMON_KERNEL}\n{CR2_KERNEL}");
        units.push((vtag, unit));
    }

    let mut drv = String::with_capacity(16384);
    drv.push_str(HOST_RT);
    for &(vtag, x_bf, y_bf) in &VARIANTS {
        let xty = if x_bf {
            "const ushort *"
        } else {
            "const float *"
        };
        let yty = if y_bf { "ushort *" } else { "float *" };
        let _ = writeln!(
            drv,
            "extern void cr2_{vtag}({xty}x, {yty}y, uint len, uint cap_bits);"
        );
    }
    drv.push_str(
        r#"
static int g_vid;
static const void *g_x;
static void *g_y;
static uint g_len, g_cap;
static void call_cr2(void) {
    switch (g_vid) {
        case 0: cr2_ff((const float *)g_x, (float *)g_y, g_len, g_cap); break;
        case 1: cr2_fb((const float *)g_x, (ushort *)g_y, g_len, g_cap); break;
        case 2: cr2_bf((const ushort *)g_x, (float *)g_y, g_len, g_cap); break;
        case 3: cr2_bb((const ushort *)g_x, (ushort *)g_y, g_len, g_cap); break;
        default: exit(9);
    }
}
static void run_case(FILE *fp, int vid, int y_bf, const void *x, uint len, uint cap) {
    uint guard = 0xdeadbeefu;
    uint bytes = y_bf ? len * 2u : len * 4u;
    uint words = (bytes + 3u) / 4u;
    uint *buf = (uint *)malloc((size_t)(words + 2u) * sizeof(uint));
    if (!buf) exit(3);
    for (uint i = 0; i < words + 2u; i++) buf[i] = guard;
    g_vid = vid;
    g_x = x;
    g_y = buf + 1;
    g_len = len;
    g_cap = cap;
    uint quads = (len + 3u) >> 2u;
    uint gx = (quads + 255u) / 256u;
    if (gx == 0u) gx = 1u;
    run_grid(gx, 1u, 256, call_cr2);
    if (buf[0] != guard || buf[words + 1u] != guard) {
        fprintf(stderr, "guard clobbered vid=%d len=%u\n", vid, len);
        exit(4);
    }
    if (y_bf) {
        const ushort *ys = (const ushort *)(buf + 1);
        for (uint i = 0; i < len; i++) {
            uint w = (uint)ys[i];
            if (fwrite(&w, sizeof(uint), 1, fp) != 1) exit(5);
        }
    } else {
        if (fwrite(buf + 1, sizeof(uint), len, fp) != len) exit(5);
    }
    free(buf);
}
int main(void) {
"#,
    );
    let _ = writeln!(
        drv,
        "    FILE *fp = fopen(\"{}\", \"wb\");\n    if (!fp) return 6;",
        out_path.display()
    );
    for (i, c) in cases.iter().enumerate() {
        let (_, x_bf, y_bf) = VARIANTS[c.variant];
        let len = c.input.len();
        if x_bf {
            let _ = write!(drv, "    static const ushort x_{i}[] = {{");
            for (j, &v) in c.input.iter().enumerate() {
                if j > 0 {
                    drv.push(',');
                }
                let _ = write!(drv, "{}u", f2bf(v));
            }
            drv.push_str("};\n");
        } else {
            let _ = write!(drv, "    static const uint x_{i}[] = {{");
            for (j, &v) in c.input.iter().enumerate() {
                if j > 0 {
                    drv.push(',');
                }
                let _ = write!(drv, "{}u", v.to_bits());
            }
            drv.push_str("};\n");
        }
        let _ = writeln!(
            drv,
            "    run_case(fp, {}, {}, x_{i}, {len}u, {}u);",
            c.variant,
            i32::from(y_bf),
            c.spec.cap.to_bits()
        );
    }
    drv.push_str("    fclose(fp);\n    return 0;\n}\n");

    let unit_refs: Vec<(&str, String)> = units.into_iter().collect();
    run_host_cl(tag, &unit_refs, &drv);

    let raw = std::fs::read(&out_path).expect("read host output");
    let _ = std::fs::remove_file(&out_path);
    let mut results = Vec::with_capacity(cases.len());
    let mut off = 0usize;
    for c in cases {
        let len = c.input.len();
        let mut words = Vec::with_capacity(len);
        for k in 0..len {
            let at = (off + k) * 4;
            words.push(u32::from_le_bytes(raw[at..at + 4].try_into().unwrap()));
        }
        off += len;
        results.push(words);
    }
    results
}

/// Decodes raw host output words into f32 values.
fn decode_out(words: &[u32], y_bf16: bool) -> Vec<f32> {
    words
        .iter()
        .map(|&w| {
            if y_bf16 {
                bf2f(w as u16)
            } else {
                f32::from_bits(w)
            }
        })
        .collect()
}

/// Checks parity against `ref_clamped_relu2`, returning error on mismatch.
fn check_parity(got: &[f32], want: &[f32], tol: f32) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("len {} != {}", got.len(), want.len()));
    }
    let mut max_abs = 0.0f32;
    let mut worst = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g.is_nan() || w.is_nan() {
            return Err(format!("NaN at {i}: got={g} want={w}"));
        }
        let d = (g - w).abs();
        if d > max_abs {
            max_abs = d;
            worst = i;
        }
    }
    if max_abs > tol {
        return Err(format!(
            "max_abs={max_abs} > {tol} at {worst} (got={} want={})",
            got[worst], want[worst]
        ));
    }
    Ok(())
}

/// Runs host-C parity, row-count bit invariance, and negative control.
pub fn cr2_host_parity() {
    let mut cases = Vec::new();

    // Four I/O variants across odd tails and Nano widths.
    for (vid, &(vtag, x_bf, y_bf)) in VARIANTS.iter().enumerate() {
        for &len in &[1usize, 3, 7, 131, 1024, 3072] {
            let cap = if len == 131 { 8.0 } else { 16.0 };
            cases.push(Cr2Case {
                name: format!("{vtag}_n{len}"),
                variant: vid,
                spec: ClampedSpec {
                    cap,
                    x_bf16: x_bf,
                    y_bf16: y_bf,
                },
                input: gen_inputs(len, 100 + (vid * 31 + len) as u64),
            });
        }
    }

    // Dense (12288) and shared (4096) FFN widths in BF16.
    for &len in &[4096usize, 12288] {
        cases.push(Cr2Case {
            name: format!("bb_ffn_{len}"),
            variant: 3,
            spec: ClampedSpec {
                cap: 16.0,
                x_bf16: true,
                y_bf16: true,
            },
            input: gen_inputs(len, 500 + len as u64),
        });
    }

    // Bit-identical row invariance across tested batch sizes.
    let row_counts = [1usize, 2, 4, 5, 8, 16];
    let inv_start = cases.len();
    for &(vid, cols) in &[(3usize, 1024usize), (3, 131), (0, 131)] {
        let (_, x_bf, y_bf) = VARIANTS[vid];
        let base_row = gen_inputs(cols, 777 + cols as u64);
        for &rows in &row_counts {
            let mut inp = Vec::with_capacity(rows * cols);
            inp.extend_from_slice(&base_row);
            for r in 1..rows {
                inp.extend(gen_inputs(cols, 900 + (r * 17) as u64));
            }
            cases.push(Cr2Case {
                name: format!("inv_v{vid}_c{cols}_r{rows}"),
                variant: vid,
                spec: ClampedSpec {
                    cap: 16.0,
                    x_bf16: x_bf,
                    y_bf16: y_bf,
                },
                input: inp,
            });
        }
    }
    // Perturb one element in row 0 at rows=8.
    let inv_neg_idx = cases.len();
    {
        let mut bad_row0 = gen_inputs(131, 777 + 131);
        bad_row0[11] = 12.0;
        let mut inp = Vec::with_capacity(8 * 131);
        inp.extend_from_slice(&bad_row0);
        for r in 1..8 {
            inp.extend(gen_inputs(131, 900 + (r * 17) as u64));
        }
        cases.push(Cr2Case {
            name: "inv_neg_c131_r8".into(),
            variant: 3,
            spec: ClampedSpec {
                cap: 16.0,
                x_bf16: true,
                y_bf16: true,
            },
            input: inp,
        });
    }

    // Negative control: clean input vs 1 perturbed element.
    let neg_idx = cases.len();
    let clean_in = gen_inputs(259, 4242);
    let mut bad_in = clean_in.clone();
    bad_in[17] = 10.0;
    let neg_spec = ClampedSpec {
        cap: 16.0,
        x_bf16: false,
        y_bf16: false,
    };
    cases.push(Cr2Case {
        name: "neg_clean".into(),
        variant: 0,
        spec: neg_spec,
        input: clean_in.clone(),
    });
    cases.push(Cr2Case {
        name: "neg_corrupt".into(),
        variant: 0,
        spec: neg_spec,
        input: bad_in,
    });

    let outputs = exec_cases("cr2-parity", &cases);

    // Verify every uncorrupted parity case against the reference.
    for (i, (c, raw)) in cases.iter().zip(&outputs).enumerate() {
        if i == neg_idx + 1 {
            continue;
        }
        let got = decode_out(raw, c.spec.y_bf16);
        let want = ref_clamped_relu2(&c.input, c.spec);
        let tol = if c.spec.y_bf16 { 1e-2 } else { 1e-5 };
        check_parity(&got, &want, tol).unwrap_or_else(|e| panic!("case {}: {e}", c.name));
    }

    // Assert bit-identical row 0 across all tested row counts.
    let mut cursor = inv_start;
    let mut ref_odd_bf16 = Vec::new();
    for (g_idx, &cols) in [1024usize, 131, 131].iter().enumerate() {
        let ref_bits = &outputs[cursor][..cols];
        if g_idx == 1 {
            ref_odd_bf16 = ref_bits.to_vec();
        }
        for r_idx in 1..row_counts.len() {
            let got_bits = &outputs[cursor + r_idx][..cols];
            assert_eq!(
                got_bits, ref_bits,
                "row 0 differed bit-for-bit at cols={cols} rows={}",
                row_counts[r_idx]
            );
        }
        cursor += row_counts.len();
    }
    assert_ne!(
        &outputs[inv_neg_idx][..131],
        ref_odd_bf16.as_slice(),
        "perturbed row 0 must break bit-exact invariance"
    );

    // Negative control must fail the exact parity assertion.
    let want_clean = ref_clamped_relu2(&clean_in, neg_spec);
    let got_bad = decode_out(&outputs[neg_idx + 1], false);
    assert!(
        check_parity(&got_bad, &want_clean, 1e-5).is_err(),
        "perturbed input must fail parity check"
    );
    assert_eq!(CR2_THREADS, 256);
}
