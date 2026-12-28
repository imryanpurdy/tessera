//! Lowering, `ocloc`, and host-CPU parity gates for `intel_norm_slice`.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port, Role,
    Row, Shape as GShape, Stage, TensorType, View, Weight,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Arg, Backend, Device, Plan, Source, lower};

use crate::common::KERNELS_KILL;
use crate::norm_slice::{NS_ENTRY_BF16, NS_ENTRY_F32, NsSourceKey, norm_slice_source};
use crate::testutil::audit::{
    AUDIT_ROWS, card_plan, decode_bytes, outputs_survive, write_host_main,
};
use crate::testutil::audit_ops::ns_graph_f32;
use crate::testutil::{
    CL_SHIM, HOST_RT, b70_platform, check_ze_limits, f2bf, other_platform, round_bf16, run_host_cl,
    ze_fields,
};

#[derive(Clone, Copy)]
enum NormForm {
    Fused,
    SplitMul,
    Bare,
}

#[derive(Clone, Copy)]
struct SliceGraphCfg {
    width: u64,
    start: u64,
    out_len: u64,
    eps: f32,
    form: NormForm,
    shared_norm: bool,
    slice_axis0: bool,
    via_reshape: bool,
    x_bf16: bool,
}

fn push_node(g: &mut Graph, op: Op, args: Vec<NodeId>, shape: Vec<DimExpr>) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty: TensorType::new(shape, DType::F32),
        numerics: None,
    });
    id
}

fn push_gain(g: &mut Graph, name: &str, width: DimExpr) -> NodeId {
    let idx = g.weights.len() as u32;
    let ty = TensorType::new(vec![width.clone()], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), vec![], vec![width])
}

fn build_slice_graph(cfg: SliceGraphCfg) -> Graph {
    let (r, w, out_d) = (
        DimExpr::from(Rows),
        DimExpr::Const(cfg.width),
        DimExpr::Const(cfg.out_len),
    );
    let x_dt = if cfg.x_bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 128)]);
    let x = NodeId(0);
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: TensorType::new(vec![r.clone(), w.clone()], x_dt),
        numerics: None,
    });
    let rw = vec![r.clone(), w.clone()];
    let norm = match cfg.form {
        NormForm::Fused => {
            let gain = push_gain(&mut g, "routed_norm", w.clone());
            push_node(
                &mut g,
                Op::Row(Row(vec![Stage::RmsNorm { eps: cfg.eps }])),
                vec![x, gain],
                rw.clone(),
            )
        }
        NormForm::SplitMul => {
            let gain = push_gain(&mut g, "routed_norm", w.clone());
            let rsh = push_node(
                &mut g,
                Op::View(View::Reshape(GShape(vec![DimExpr::Const(1), w.clone()]))),
                vec![gain],
                vec![DimExpr::Const(1), w.clone()],
            );
            let exp = push_node(
                &mut g,
                Op::View(View::Expand {
                    axis: 0,
                    to: r.clone(),
                }),
                vec![rsh],
                rw.clone(),
            );
            let rms = push_node(
                &mut g,
                Op::Row(Row(vec![Stage::Rms { eps: cfg.eps }])),
                vec![x],
                rw.clone(),
            );
            push_node(&mut g, Op::Row(Row(vec![Stage::Mul])), vec![rms, exp], rw)
        }
        NormForm::Bare => push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Rms { eps: cfg.eps }])),
            vec![x],
            rw,
        ),
    };
    let slice_in = if cfg.via_reshape {
        let shape = vec![r.clone(), DimExpr::Const(1), w.clone()];
        push_node(
            &mut g,
            Op::View(View::Reshape(GShape(shape.clone()))),
            vec![norm],
            shape,
        )
    } else {
        norm
    };
    let (axis, out_shape) = if cfg.slice_axis0 {
        (0u32, vec![DimExpr::Const(1), w.clone()])
    } else if cfg.via_reshape {
        (2u32, vec![r.clone(), DimExpr::Const(1), out_d.clone()])
    } else {
        (1u32, vec![r.clone(), out_d.clone()])
    };
    let sl = push_node(
        &mut g,
        Op::View(View::Slice {
            axis,
            start: DimExpr::Const(cfg.start),
            len: if cfg.slice_axis0 {
                DimExpr::Const(1)
            } else {
                out_d
            },
        }),
        vec![slice_in],
        out_shape,
    );
    let mut outputs = vec![Output {
        role: Role::Logits,
        node: sl,
    }];
    if cfg.shared_norm {
        outputs.push(Output {
            role: Role::Logits,
            node: norm,
        });
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Logits,
            ty: TensorType::new(vec![r, w], x_dt),
        }],
        outputs,
    });
    g
}

fn lower_ns(
    plat: &Platform,
    cfg: SliceGraphCfg,
    rows: u64,
    w_bf16: bool,
    knob: Option<&str>,
) -> Plan {
    let form_of = |bf| if bf { BF16_FORM } else { F32_FORM };
    let xf = form_of(cfg.x_bf16);
    let mut dev = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(form_of(w_bf16)).activations(xf).outputs(xf));
    if let Some(k) = knob {
        dev.knobs.parse(k).expect("parse norm_slice knob");
    }
    lower(&build_slice_graph(cfg), 0, &[(Rows, rows)], &dev).expect("lower norm_slice")
}

fn ns_entry(plan: &Plan) -> Option<String> {
    plan.steps
        .iter()
        .find_map(|s| (s.rule == "intel_norm_slice").then(|| s.kernel.entry().to_string()))
}

fn check_launch(plan: &Plan, rows: u32, width: usize, start: usize, out_len: usize) {
    let step = plan
        .steps
        .iter()
        .find(|s| s.rule == "intel_norm_slice")
        .expect("norm_slice step");
    let la = step.launches();
    assert_eq!(la.len(), 1);
    assert_eq!(la[0].args.len(), 4, "four arguments (28 B)");
    assert!(matches!(&la[0].args[3], Arg::Value(v) if v.as_slice() == rows.to_le_bytes()));
    if let Source::Fixed { text, .. } = step.kernel.source() {
        let src = text.0[Backend::Intel as usize];
        assert!(src.contains(&format!("#define NS_WIDTH {width}u")));
        assert!(src.contains(&format!("#define NS_START {start}u")));
        assert!(src.contains(&format!("#define NS_OUT_LEN {out_len}u")));
    }
}

/// Verifies TP4 rank-slice lowering across F32, BF16, and fallbacks.
pub fn lowering_gate() {
    let b70 = b70_platform();
    for form in [NormForm::Fused, NormForm::SplitMul, NormForm::Bare] {
        for start in [0u64, 192, 384, 576] {
            for (x_bf16, w_bf16) in [(false, false), (false, true), (true, true)] {
                let want = if x_bf16 { NS_ENTRY_BF16 } else { NS_ENTRY_F32 };
                let cfg = SliceGraphCfg {
                    width: 768,
                    start,
                    out_len: 192,
                    eps: 1e-6,
                    form,
                    shared_norm: false,
                    slice_axis0: false,
                    via_reshape: start == 384,
                    x_bf16,
                };
                for rows in [1u64, 4, 16, 64] {
                    let p = lower_ns(&b70, cfg, rows, w_bf16, None);
                    assert_eq!(ns_entry(&p).as_deref(), Some(want));
                    assert_eq!(p.steps.len(), 1, "fused norm_slice removes slice step");
                    check_launch(&p, rows as u32, 768, start as usize, 192);
                }
            }
        }
    }

    let base = SliceGraphCfg {
        width: 768,
        start: 192,
        out_len: 192,
        eps: 1e-6,
        form: NormForm::Fused,
        shared_norm: false,
        slice_axis0: false,
        via_reshape: false,
        x_bf16: true,
    };
    let wide = SliceGraphCfg {
        width: 3072,
        start: 768,
        out_len: 768,
        ..base
    };
    let pw = lower_ns(&b70, wide, 4, true, None);
    assert_eq!(ns_entry(&pw).as_deref(), Some(NS_ENTRY_BF16));
    check_launch(&pw, 4, 3072, 768, 768);

    let declines = [
        (
            &b70,
            SliceGraphCfg {
                shared_norm: true,
                ..base
            },
            None,
        ),
        (
            &b70,
            SliceGraphCfg {
                slice_axis0: true,
                start: 0,
                ..base
            },
            None,
        ),
        (&b70, SliceGraphCfg { start: 2, ..base }, None),
        (
            &b70,
            SliceGraphCfg {
                out_len: 190,
                ..base
            },
            None,
        ),
        (&other_platform(), base, None),
        (&b70, base, Some("intel_norm_slice:on=0")),
    ];
    for (plat, cfg, knob) in declines {
        assert_eq!(ns_entry(&lower_ns(plat, cfg, 4, true, knob)), None);
    }
    // Grid-Y > 65535 declines cleanly.
    let mut g_big = build_slice_graph(base);
    g_big.dims[0] = Dim::bounded(Rows, u64::from(u32::MAX));
    let dev = Device::default().on(b70).pinned(
        Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM),
    );
    let big_rows = 65_535u64 * 65_535 + 1;
    let res = lower(&g_big, 0, &[(Rows, big_rows)], &dev);
    assert!(res.map(|p| ns_entry(&p).is_none()).unwrap_or(true));
}

/// Checks launches at 1 to 64 rows and card readability.
pub fn ns_readable() {
    for &(w, ol, starts) in &[
        (768u64, 192u64, [0u64, 192, 384, 576]),
        (3072, 768, [0, 768, 1536, 2304]),
    ] {
        for bf16 in [true, false] {
            let g_mm = ns_graph_f32(w, starts[1], ol, true, bf16);
            let want = if bf16 { NS_ENTRY_BF16 } else { NS_ENTRY_F32 };
            for &rows in &AUDIT_ROWS {
                let p = card_plan(&g_mm, rows, bf16, bf16, None);
                assert_eq!(ns_entry(&p).as_deref(), Some(want), "w={w} r={rows}");
                check_launch(&p, rows as u32, w as usize, starts[1] as usize, ol as usize);
            }
        }
        for start in starts {
            let g = ns_graph_f32(w, start, ol, false, true);
            for rows in [1u64, 3, 16, 512] {
                let p = card_plan(&g, rows, true, false, None);
                assert!(outputs_survive(&p, "intel_norm_slice"));
                check_launch(&p, rows as u32, w as usize, start as usize, ol as usize);
            }
        }
    }
}

/// Spawns child probe confirming `TESSERA_DISABLE_INTEL_KERNELS=1`.
pub fn kill_gate() {
    let bin = std::env::current_exe().expect("test binary path");
    let status = Command::new(bin)
        .env(KERNELS_KILL, "1")
        .args(["--exact", "ns_kill_probe", "--nocapture"])
        .status()
        .expect("spawn ns_kill_probe");
    assert!(status.success(), "ns_kill_probe exited {status}");
}

/// Child probe verifying `TESSERA_DISABLE_INTEL_KERNELS` kill switch.
#[allow(
    clippy::disallowed_methods,
    reason = "reads kill switch verified by kill_gate"
)]
pub fn kill_probe() {
    let cfg = SliceGraphCfg {
        width: 768,
        start: 192,
        out_len: 192,
        eps: 1e-6,
        form: NormForm::Fused,
        shared_norm: false,
        slice_axis0: false,
        via_reshape: false,
        x_bf16: true,
    };
    let plan = lower_ns(&b70_platform(), cfg, 4, true, None);
    let killed = std::env::var_os(KERNELS_KILL).as_deref() == Some(std::ffi::OsStr::new("1"));
    let expected = (!killed).then_some(NS_ENTRY_BF16);
    assert_eq!(ns_entry(&plan).as_deref(), expected, "kill={killed}");
}

fn check_ze(src_text: &str, tag: &str) {
    check_ze_limits(src_text, tag);
    let root = Path::new("/tmp").join(format!("tessera-ns-ze-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let out_dir = root.join("bin");
    std::fs::create_dir_all(&out_dir).expect("mkdir ze");
    let cl_file = root.join("unit.cl");
    std::fs::write(&cl_file, src_text).expect("write cl");
    let Ok(res) = Command::new("ocloc")
        .args(["compile", "-file"])
        .arg(&cl_file)
        .args(["-device", "0xe223", "-out_dir"])
        .arg(&out_dir)
        .args(["-options", ""])
        .output()
    else {
        let _ = std::fs::remove_dir_all(&root);
        return;
    };
    assert!(res.status.success(), "{tag}: ocloc failed");
    let bin = std::fs::read_dir(&out_dir)
        .expect("read dir")
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "bin"))
        .expect("ocloc bin");
    if let Ok(elf) = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(&bin)
        .output()
    {
        let meta = String::from_utf8_lossy(&elf.stdout);
        assert_eq!(ze_fields(&meta, "slm_size:"), vec![32], "{tag}: slm != 32");
        let n_args = meta.matches("arg_index:").count();
        assert_eq!(
            n_args, 4,
            "{tag}: expected 4 runtime args (28 B), got {n_args}"
        );
    }
    if let Ok(sec) = Command::new("readelf").args(["-WS"]).arg(&bin).output() {
        for line in String::from_utf8_lossy(&sec.stdout).lines() {
            if line.contains(".text.") && line.contains("PROGBITS") {
                let cols: Vec<&str> = line.split_whitespace().collect();
                if let Some(pos) = cols.iter().position(|c| c.starts_with(".text."))
                    && let Ok(sz) = usize::from_str_radix(cols[pos + 4], 16)
                {
                    assert!(sz < 15 * 1024, "{tag}: .text {sz} B >= 15 KB");
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Offline `ocloc -device 0xe223` check of six texts.
pub fn ocloc_gate() {
    let eps_b = 1e-6f32.to_bits();
    let specs = [
        ("3072_bf", true, 3072, 768, 768, 7u32),
        ("3072_f32", false, 3072, 768, 768, 4),
        ("768_r0", true, 768, 0, 192, 6),
        ("768_r1", true, 768, 192, 192, 6),
        ("768_r3", true, 768, 576, 192, 7),
        ("1024_gen", true, 1024, 256, 256, 7),
    ];
    for (tag, x_bf16, width, start, out_len, flags) in specs {
        let src = norm_slice_source(NsSourceKey {
            x_bf16,
            width,
            start,
            out_len,
            eps_bits: eps_b,
            flags,
        });
        check_ze(src, tag);
    }
}

#[derive(Clone, Copy)]
struct ParitySpec {
    rows: usize,
    width: usize,
    start: usize,
    out_len: usize,
    eps: f32,
    x_bf16: bool,
    w_bf16: bool,
    y_bf16: bool,
    has_w: bool,
    mid_bf16: bool,
    norm_bf16: bool,
}

impl ParitySpec {
    fn flags(self) -> u32 {
        u32::from(self.w_bf16)
            | (u32::from(self.y_bf16) << 1)
            | (u32::from(self.has_w) << 2)
            | (u32::from(self.mid_bf16) << 3)
            | (u32::from(self.norm_bf16) << 4)
    }

    fn key(self) -> NsSourceKey {
        NsSourceKey {
            x_bf16: self.x_bf16,
            width: self.width,
            start: self.start,
            out_len: self.out_len,
            eps_bits: self.eps.to_bits(),
            flags: self.flags(),
        }
    }
}

fn ref_norm_slice(x: &[f32], w: &[f32], sp: ParitySpec) -> Vec<f32> {
    let mut out = Vec::with_capacity(sp.rows * sp.out_len);
    for r in 0..sp.rows {
        let row: Vec<f32> = (0..sp.width)
            .map(|c| {
                let raw = x[r * sp.width + c];
                if sp.x_bf16 { round_bf16(raw) } else { raw }
            })
            .collect();
        let amax = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let mean_sq: f64 = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (sp.width as f64);
        let inv = if amax > 0.0 && (!mean_sq.is_finite() || mean_sq == 0.0) {
            let s = f64::from(amax);
            let rs: f64 = row
                .iter()
                .map(|&v| {
                    let q = f64::from(v) / s;
                    q * q
                })
                .sum::<f64>()
                / (sp.width as f64);
            (1.0f64 / (rs + f64::from(sp.eps) / (s * s)).sqrt() / s) as f32
        } else {
            (1.0f64 / (mean_sq + f64::from(sp.eps)).sqrt()) as f32
        };
        for c in sp.start..(sp.start + sp.out_len) {
            let mut v = row[c] * inv;
            if sp.mid_bf16 {
                v = round_bf16(v);
            }
            if sp.has_w {
                v *= if sp.w_bf16 { round_bf16(w[c]) } else { w[c] };
            }
            if sp.y_bf16 || sp.norm_bf16 {
                v = round_bf16(v);
            }
            out.push(v);
        }
    }
    out
}

fn fill_seq(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let mut s = (i as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(seed);
            s = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            s = (s ^ (s >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let u = ((s ^ (s >> 31)) >> 40) as f32 * (1.0 / 8_388_608.0) - 1.0;
            u * scale
        })
        .collect()
}

fn write_u_arr<T: std::fmt::Display>(dst: &mut String, ty: &str, name: &str, vals: &[T]) {
    let _ = writeln!(
        dst,
        "static const {ty} __attribute__((aligned(16))) {name}[{}] = {{",
        vals.len().max(1)
    );
    for (ci, ch) in vals.chunks(16).enumerate() {
        let mut s = ch
            .iter()
            .map(|v| format!("{v}u"))
            .collect::<Vec<_>>()
            .join(",");
        if (ci + 1) * 16 < vals.len() {
            s.push(',');
        }
        let _ = writeln!(dst, "{s}");
    }
    dst.push_str("};\n");
}

fn emit_pair_arr(dst: &mut String, x: &[f32], w: &[f32], bf16: bool) {
    if bf16 {
        let xb: Vec<u16> = x.iter().map(|&v| f2bf(v)).collect();
        let wb: Vec<u16> = w.iter().map(|&v| f2bf(v)).collect();
        write_u_arr(dst, "ushort", "g_x", &xb);
        write_u_arr(dst, "ushort", "g_w", &wb);
    } else {
        let xu: Vec<u32> = x.iter().map(|&v| v.to_bits()).collect();
        let wu: Vec<u32> = w.iter().map(|&v| v.to_bits()).collect();
        write_u_arr(dst, "uint", "g_x", &xu);
        write_u_arr(dst, "uint", "g_w", &wu);
    }
}

/// Runs the kernel on host-C and decodes outputs.
pub fn ns_eval(tag: &str, dims: [usize; 4], bf16: bool, x: &[f32], gain: &[f32]) -> Vec<f32> {
    let [rows, width, start, out_len] = dims;
    let out_path = Path::new("/tmp").join(format!("tessera-ns-{tag}-{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let entry = if bf16 { NS_ENTRY_BF16 } else { NS_ENTRY_F32 };
    let xty = if bf16 {
        "const ushort*"
    } else {
        "const float*"
    };
    let flags = u32::from(bf16) | (u32::from(bf16) << 1) | (1u32 << 2);
    let src = norm_slice_source(NsSourceKey {
        x_bf16: bf16,
        width,
        start,
        out_len,
        eps_bits: 1e-6f32.to_bits(),
        flags,
    });
    let unit = format!("{CL_SHIM}\n{src}");
    let yb = rows * out_len * if bf16 { 2 } else { 4 };
    let mut drv = String::from(HOST_RT);
    let _ = writeln!(drv, "extern void {entry}({xty},const void*,void*,uint);");
    emit_pair_arr(&mut drv, x, gain, bf16);
    let _ = writeln!(drv, "static uchar __attribute__((aligned(16))) g_y[{yb}];");
    let call = format!("{entry}(({xty})g_x,g_w,g_y,{rows}u);");
    write_host_main(
        &mut drv,
        &[(call.as_str(), rows, 1, 64)],
        &out_path,
        &[("g_y", yb)],
    );
    run_host_cl(tag, &[(tag, unit)], &drv);
    let raw = std::fs::read(&out_path).expect("read ns");
    let _ = std::fs::remove_file(&out_path);
    decode_bytes(&raw[..yb], bf16)
}

fn run_ns_case(tag: &str, sp: ParitySpec, x: &[f32], w: &[f32], ref_override: Option<&[f32]>) {
    let (owned_ref, expect_fail) = match ref_override {
        Some(r) => (r.to_vec(), true),
        None => (ref_norm_slice(x, w, sp), false),
    };
    let entry = if sp.x_bf16 {
        NS_ENTRY_BF16
    } else {
        NS_ENTRY_F32
    };
    let unit = format!("{CL_SHIM}\n{}", norm_slice_source(sp.key()));
    let mut drv = String::from(HOST_RT);
    let x_cty = if sp.x_bf16 {
        "const ushort *"
    } else {
        "const float *"
    };
    let _ = writeln!(
        drv,
        "extern void {entry}({x_cty}, const void *, void *, uint);"
    );
    if sp.x_bf16 {
        let xb: Vec<u16> = x.iter().map(|&v| f2bf(v)).collect();
        write_u_arr(&mut drv, "ushort", "g_x", &xb);
    } else {
        let xu: Vec<u32> = x.iter().map(|&v| v.to_bits()).collect();
        write_u_arr(&mut drv, "uint", "g_xu", &xu);
    }
    if sp.w_bf16 {
        let wb: Vec<u16> = w.iter().map(|&v| f2bf(v)).collect();
        write_u_arr(&mut drv, "ushort", "g_w", &wb);
    } else {
        let wu: Vec<u32> = w.iter().map(|&v| v.to_bits()).collect();
        write_u_arr(&mut drv, "uint", "g_w", &wu);
    }
    let ru: Vec<u32> = owned_ref.iter().map(|&v| v.to_bits()).collect();
    write_u_arr(&mut drv, "uint", "g_ref", &ru);

    let (y_len, guard) = (sp.rows * sp.out_len, 16usize);
    let y_ty = if sp.y_bf16 { "ushort" } else { "float" };
    let x_pass = if sp.x_bf16 {
        "g_x"
    } else {
        "(const float *)g_xu"
    };
    let rd_got = if sp.y_bf16 {
        "ik_bf2f_h(g_y[i + 16])"
    } else {
        "g_y[i + 16]"
    };
    let tol = if sp.y_bf16 || sp.mid_bf16 || sp.norm_bf16 {
        "fmaxf(2e-4f, fabsf(rv) * 0.02f)"
    } else {
        "1e-4f"
    };
    let has_nan = i32::from(x.iter().any(|v| v.is_nan()));
    let _ = writeln!(
        drv,
        r#"static {y_ty} __attribute__((aligned(16))) g_y[{tot}];
static float ik_bf2f_h(ushort h) {{ uint u = (uint)h << 16u; float f; memcpy(&f, &u, 4); return f; }}
static void run_one(void) {{ {entry}({x_pass}, g_w, g_y + {guard}, {rows}u); }}
int main(void) {{
    memset(g_y, 0x5A, sizeof(g_y));
    run_grid({rows}u, 1u, 64, run_one);
    const unsigned char *raw = (const unsigned char *)g_y;
    size_t esz = sizeof(g_y[0]);
    for (size_t i = 0; i < {guard} * esz; i++) {{
        if (raw[i] != 0x5Au || raw[({guard} + {y_len}) * esz + i] != 0x5Au) {{
            fprintf(stderr, "guard clobbered\n"); return 1;
        }}
    }}
    if ({has_nan}) {{
        for (size_t i = 0; i < {y_len}; i++) {{
            float gv = {rd_got};
            if (!isnan(gv)) {{ fprintf(stderr, "NaN did not propagate\n"); return 1; }}
        }}
        return 0;
    }}
    const float *rf = (const float *)g_ref;
    int bad = 0; float max_abs = 0.0f;
    for (size_t i = 0; i < {y_len}; i++) {{
        float gv = {rd_got}, rv = rf[i], d = fabsf(gv - rv);
        if (d > max_abs) max_abs = d;
        if (isnan(gv) || isinf(gv) || d > {tol}) bad++;
    }}
    if ({want_fail}) {{ return bad == 0 ? 1 : 0; }}
    if (bad != 0) {{ fprintf(stderr, "parity fail bad=%d max=%g\n", bad, max_abs); return 1; }}
    return 0;
}}"#,
        tot = y_len + 2 * guard,
        rows = sp.rows,
        want_fail = i32::from(expect_fail),
    );
    run_host_cl(tag, &[("ns", unit)], &drv);
}

/// Host-C parity across shapes, forms and extreme values.
pub fn parity_main() {
    let (w768, x768) = (fill_seq(768, 1.4, 11), fill_seq(4 * 768, 2.0, 12));
    for (rk, start) in [0usize, 192, 384, 576].into_iter().enumerate() {
        let sp = ParitySpec {
            rows: 4,
            width: 768,
            start,
            out_len: 192,
            eps: 1e-6,
            x_bf16: rk % 2 == 1,
            w_bf16: rk >= 1,
            y_bf16: rk == 3,
            has_w: true,
            mid_bf16: rk == 2,
            norm_bf16: rk == 1,
        };
        run_ns_case(&format!("ns_tp4_r{rk}"), sp, &x768, &w768, None);
    }

    // 3072 -> 768 across four TP4 slices.
    let (w3072, x3072) = (fill_seq(3072, 1.2, 21), fill_seq(3 * 3072, 1.5, 22));
    for (rk, start) in [0usize, 768, 1536, 2304].into_iter().enumerate() {
        let sp = ParitySpec {
            rows: 3,
            width: 3072,
            start,
            out_len: 768,
            eps: 1e-5,
            x_bf16: rk != 0,
            w_bf16: rk >= 2,
            y_bf16: rk != 0,
            has_w: rk != 3,
            mid_bf16: false,
            norm_bf16: false,
        };
        run_ns_case(&format!("ns_3072_r{rk}"), sp, &x3072, &w3072, None);
    }

    // 1024 -> 256, odd tail 20 -> 8, and 3840 -> 768.
    let (w1024, x1024) = (fill_seq(1024, 1.3, 31), fill_seq(3 * 1024, 1.6, 32));
    let sp_gen = ParitySpec {
        rows: 3,
        width: 1024,
        start: 256,
        out_len: 256,
        eps: 1e-6,
        x_bf16: true,
        w_bf16: true,
        y_bf16: true,
        has_w: true,
        mid_bf16: false,
        norm_bf16: false,
    };
    run_ns_case("ns_gen_1024", sp_gen, &x1024, &w1024, None);
    let sp_tail = ParitySpec {
        rows: 2,
        width: 20,
        start: 4,
        out_len: 8,
        x_bf16: false,
        w_bf16: false,
        y_bf16: false,
        ..sp_gen
    };
    run_ns_case("ns_tail_20", sp_tail, &x768[..40], &w768[..20], None);
    let (w3840, x3840) = (fill_seq(3840, 1.1, 41), fill_seq(2 * 3840, 1.4, 42));
    let sp_wide = ParitySpec {
        rows: 2,
        width: 3840,
        start: 1536,
        out_len: 768,
        ..sp_gen
    };
    run_ns_case("ns_wide_3840", sp_wide, &x3840, &w3840, None);

    // Bare unweighted 768->192, overflow (1e20), underflow (1e-20), NaN.
    let sp_bare = ParitySpec {
        rows: 2,
        width: 768,
        start: 192,
        out_len: 192,
        eps: 1e-6,
        x_bf16: false,
        w_bf16: false,
        y_bf16: false,
        has_w: false,
        mid_bf16: false,
        norm_bf16: false,
    };
    run_ns_case("ns_bare_f32", sp_bare, &x768[..2 * 768], &w768, None);
    let mut x_ext = vec![0.0f32; 3 * 768];
    for c in 0..768 {
        x_ext[768 + c] = if c % 2 == 0 { 1e20 } else { -1e20 };
        x_ext[2 * 768 + c] = if c % 2 == 0 { 1e-20 } else { -1e-20 };
    }
    let sp_ovf = ParitySpec {
        rows: 3,
        start: 384,
        has_w: true,
        ..sp_bare
    };
    run_ns_case("ns_ext_ovf", sp_ovf, &x_ext, &w768, None);
    run_ns_case(
        "ns_ext_udf",
        ParitySpec {
            rows: 1,
            eps: 0.0,
            ..sp_ovf
        },
        &x_ext[2 * 768..],
        &w768,
        None,
    );
    let mut x_nan = x3072[..3072].to_vec();
    x_nan[17] = f32::NAN;
    let sp_nan = ParitySpec {
        rows: 1,
        width: 3072,
        start: 768,
        out_len: 768,
        has_w: true,
        ..sp_bare
    };
    run_ns_case("ns_nan_3072", sp_nan, &x_nan, &w3072, None);

    // Negative controls: flip one x or one w element.
    let good_sp = ParitySpec {
        rows: 2,
        start: 192,
        has_w: true,
        ..sp_bare
    };
    let good_ref = ref_norm_slice(&x768[..2 * 768], &w768, good_sp);
    let mut bad_x = x768[..2 * 768].to_vec();
    bad_x[0] += 50.0;
    run_ns_case("ns_neg_x", good_sp, &bad_x, &w768, Some(&good_ref));
    let mut bad_w = w768.clone();
    bad_w[200] += 2.0;
    run_ns_case(
        "ns_neg_w",
        good_sp,
        &x768[..2 * 768],
        &bad_w,
        Some(&good_ref),
    );
}

/// Bit-exact row invariance across m=1,2,3,4,5,8,16 + neg control.
pub fn parity_invar() {
    for &(ctag, width, start, out_len, x_bf16) in &[
        ("f32_768", 768usize, 384usize, 192usize, false),
        ("bf16_768", 768, 192, 192, true),
        ("bf16_3072", 3072, 768, 768, true),
    ] {
        let tracked = fill_seq(width, 1.5, 901);
        let dist = fill_seq(16 * width, 1.5, 902);
        let w = fill_seq(width, 1.1, 903);
        let sp = ParitySpec {
            rows: 16,
            width,
            start,
            out_len,
            eps: 1e-6,
            x_bf16,
            w_bf16: x_bf16,
            y_bf16: x_bf16,
            has_w: true,
            mid_bf16: false,
            norm_bf16: false,
        };
        let entry = if x_bf16 { NS_ENTRY_BF16 } else { NS_ENTRY_F32 };
        let unit = format!("{CL_SHIM}\n{}", norm_slice_source(sp.key()));
        let mut drv = String::from(HOST_RT);
        let x_cty = if x_bf16 {
            "const ushort *"
        } else {
            "const float *"
        };
        let _ = writeln!(
            drv,
            "extern void {entry}({x_cty}, const void *, void *, uint);"
        );
        if x_bf16 {
            let tb: Vec<u16> = tracked.iter().map(|&v| f2bf(v)).collect();
            let db: Vec<u16> = dist.iter().map(|&v| f2bf(v)).collect();
            let wb: Vec<u16> = w.iter().map(|&v| f2bf(v)).collect();
            write_u_arr(&mut drv, "ushort", "g_trk", &tb);
            write_u_arr(&mut drv, "ushort", "g_dist", &db);
            write_u_arr(&mut drv, "ushort", "g_w", &wb);
        } else {
            let tu: Vec<u32> = tracked.iter().map(|&v| v.to_bits()).collect();
            let du: Vec<u32> = dist.iter().map(|&v| v.to_bits()).collect();
            let wu: Vec<u32> = w.iter().map(|&v| v.to_bits()).collect();
            write_u_arr(&mut drv, "uint", "g_trk", &tu);
            write_u_arr(&mut drv, "uint", "g_dist", &du);
            write_u_arr(&mut drv, "uint", "g_w", &wu);
        }
        let ety = if x_bf16 { "ushort" } else { "uint" };
        let x_cast = if x_bf16 { "g_x" } else { "(const float *)g_x" };
        let (max_x, max_y) = (16 * width, 16 * out_len);
        let _ = writeln!(
            drv,
            r#"static {ety} __attribute__((aligned(16))) g_x[{max_x}];
static {ety} __attribute__((aligned(16))) g_y[{max_y}];
static {ety} g_base[{out_len}];
static uint g_cur_m;
static void run_one(void) {{ {entry}({x_cast}, g_w, g_y, g_cur_m); }}
static void launch_m(uint m, uint slot, int perturb) {{
    memcpy(g_x, g_dist, (size_t)m * {width}u * sizeof({ety}));
    memcpy(g_x + (size_t)slot * {width}u, g_trk, {width}u * sizeof({ety}));
    if (perturb) g_x[(size_t)slot * {width}u + {start}u] ^= (sizeof({ety}) == 2 ? 0x3f80u : 0x3f800000u);
    g_cur_m = m; run_grid(m, 1u, 64, run_one);
}}
int main(void) {{
    launch_m(1u, 0u, 0);
    memcpy(g_base, g_y, {out_len}u * sizeof({ety}));
    const uint ms[6] = {{2u, 3u, 4u, 5u, 8u, 16u}};
    const uint slots[6] = {{1u, 2u, 2u, 3u, 5u, 11u}};
    for (int i = 0; i < 6; i++) {{
        launch_m(ms[i], slots[i], 0);
        if (memcmp(g_base, g_y + (size_t)slots[i] * {out_len}u, {out_len}u * sizeof({ety})) != 0) return 1;
    }}
    launch_m(5u, 3u, 1);
    if (memcmp(g_base, g_y + 3u * {out_len}u, {out_len}u * sizeof({ety})) == 0) return 1;
    return 0;
}}"#
        );
        run_host_cl(&format!("ns_inv_{ctag}"), &[("ns", unit)], &drv);
    }
}
