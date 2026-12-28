//! Host parity, lowering, and `ocloc` harness for `intel_norm_gate`.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Bf16, DType, Graph};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Compute, Device, Plan, lower};
use tessera_testkit::graphs::{PostGateNorm as PostGraphSpec, post_gate_norm};

use super::gdp_gates::full_gdp_graph;
use crate::common::{COMMON_KERNEL, GDP_FUSE_KILL, gdp_fuse_allowed};
use crate::norm_gate::{
    NG_ENTRY_W1, NG_ENTRY_W4, NG_KERNEL, NG_RULE, NgFastKey, ng_fast_source, ng_source_text,
};
use crate::testutil::{
    CARD_ROWS, CL_SHIM, HOST_RT, INVAR_ROWS, b70_platform, bf2f, check_ze_extra, f2bf, gen_vec,
    other_platform, round_bf16, run_host_cl, slot_readable, step_sig,
};

/// The knob for the forms with four arguments.
const SHORT_ARGS: &str = "intel_norm_gate:fixed=2";

/// Reads one `u32` scalar launch argument from `step`.
pub(crate) fn step_u32_arg(step: &tessera_lower::Step, idx: usize) -> u32 {
    let la = step.launches();
    match &la[0].args[idx] {
        tessera_lower::Arg::Value(v) => u32::from_le_bytes(v[..4].try_into().unwrap()),
        _ => panic!("expected u32 arg at {idx}"),
    }
}

/// Checks `got` against `want` within `max_ulps` BF16 steps.
pub fn check_bf16_ulps(got: &[f32], want: &[f32], max_ulps: u32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: len mismatch");
    let ord = |v: f32| -> i32 {
        let b = Bf16::from(v).0;
        if (b & 0x7fff) == 0 {
            0
        } else if (b & 0x8000) != 0 {
            -((b & 0x7fff) as i32)
        } else {
            b as i32
        }
    };
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let d = if g.is_nan() || w.is_nan() {
            u32::MAX
        } else {
            ord(g).abs_diff(ord(w))
        };
        assert!(d <= max_ulps, "{tag}[{i}]: got={g} want={w} ulps={d}");
    }
}

/// Lowers `graph` at `rows` and collects planned kernel names.
fn lowered_names(graph: &Graph, rows: u64, dev: &Device) -> Vec<String> {
    let plan = lower(graph, 0, &[(Rows, rows)], dev).expect("lower post-gate graph");
    plan.steps
        .iter()
        .map(|s| s.kernel.name().to_string())
        .collect()
}

/// Builds a `PostGateNorm` testkit graph for lowering verification.
fn ng_graph(groups: u64, head_dim: u64, act: Act, has_d: bool, bf16: bool) -> Graph {
    post_gate_norm(&PostGraphSpec {
        heads: groups,
        head_dim,
        groups,
        act,
        eps: 1e-6,
        has_d,
        bf16,
        max_rows: 64,
    })
}

/// Checks B70 lowering selection, non-B70 fallback, knob, and kill switch.
pub fn ng_lowering_gate() {
    let cfgs = [
        (24u64, 64u64, Act::Silu, false, true, 1u64),
        (6, 64, Act::Silu, false, true, 1),
        (24, 64, Act::Silu, false, false, 4),
        (6, 64, Act::Sigmoid, false, true, 16),
        (6, 64, Act::Silu, true, true, 1),
        (6, 64, Act::Sigmoid, true, false, 8),
    ];
    let has = |g: &Graph, r, d: &Device| lowered_names(g, r, d).iter().any(|n| n == NG_RULE);
    for &(groups, hd, act, has_d, bf16, rows) in &cfgs {
        let g = ng_graph(groups, hd, act, has_d, bf16);
        let f = if bf16 { BF16_FORM } else { F32_FORM };
        let pins = Pins::default().activations(f).outputs(f);
        assert!(has(
            &g,
            rows,
            &Device::default().on(b70_platform()).pinned(pins.clone())
        ));
        assert!(!has(
            &g,
            rows,
            &Device::default().on(other_platform()).pinned(pins.clone())
        ));
        let mut off = Device::default().on(b70_platform()).pinned(pins);
        off.knobs.parse("intel_norm_gate:on=0").expect("knob on=0");
        assert!(!has(&g, rows, &off));
    }
    // Run kill-switch probe in a clean child process.
    let exe = std::env::current_exe().expect("test executable");
    let args = ["--exact", "ng_kill_probe", "--nocapture"];
    let out = Command::new(exe)
        .env(GDP_FUSE_KILL, "1")
        .args(args)
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "kill: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Child-process probe asserting `TESSERA_DISABLE_INTEL_GDP_FUSE=1` disables `intel_norm_gate`.
pub fn ng_kill_probe() {
    if gdp_fuse_allowed() {
        return;
    }
    let g = ng_graph(24, 64, Act::Silu, false, true);
    let pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    let names = lowered_names(&g, 1, &Device::default().on(b70_platform()).pinned(pins));
    assert!(
        !names.iter().any(|n| n == NG_RULE),
        "kill failed: {names:?}"
    );
}

/// Checks fast text size and 32-byte payload bounds.
fn check_fast_elf(src: &str, tag: &str) {
    let dir = Path::new("/tmp").join(format!("tessera-{tag}-sz-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (od, sf) = (dir.join("out"), dir.join("k.cl"));
    std::fs::create_dir_all(&od).expect("mkdir sz");
    std::fs::write(&sf, src).expect("write cl");
    let sf_s = sf.to_str().unwrap();
    let od_s = od.to_str().unwrap();
    let args = [
        "compile", "-device", "0xe223", "-options", "", "-file", sf_s, "-out_dir", od_s,
    ];
    if let Ok(res) = Command::new("ocloc").args(args).output() {
        assert!(res.status.success(), "{tag}: ocloc failed");
        let bin = std::fs::read_dir(&od)
            .expect("list sz")
            .filter_map(|e| Some(e.ok()?.path()))
            .find(|p| p.extension().is_some_and(|e| e == "bin"))
            .expect("missing .bin");
        if let Ok(sec) = Command::new("readelf").args(["-WS"]).arg(&bin).output() {
            let mut saw = false;
            for ln in String::from_utf8_lossy(&sec.stdout).lines() {
                if ln.contains("PROGBITS") && ln.contains(".text.") {
                    let t: Vec<_> = ln.split_whitespace().collect();
                    let sz = usize::from_str_radix(t[t.len() - 6], 16).unwrap_or(0);
                    assert!(sz > 0 && sz < 15_360, "{tag}: .text {sz}B >= 15 KiB");
                    saw = true;
                }
            }
            assert!(saw, "{tag}: missing .text section");
        }
        if let Ok(ze) = Command::new("readelf")
            .args(["-p", ".ze_info"])
            .arg(&bin)
            .output()
        {
            let (mut arg_bytes, mut exp) = (0usize, false);
            for ln in String::from_utf8_lossy(&ze.stdout).lines() {
                let s = ln.trim().replace("\\n", "");
                if s.starts_with("- arg_type:") {
                    exp = s.contains("arg_bypointer") || s.contains("arg_byvalue");
                } else if exp && let Some(rhs) = s.strip_prefix("size:") {
                    arg_bytes += rhs.trim().parse::<usize>().unwrap_or(0);
                    exp = false;
                }
            }
            assert!(
                arg_bytes > 0 && arg_bytes <= 32,
                "{tag}: argB {arg_bytes} > 32"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `ocloc -device 0xe223` builds general and fast entries.
pub fn ng_ze_gate() {
    check_ze_extra(
        ng_source_text(""),
        "norm-gate",
        true,
        &[NG_ENTRY_W1, NG_ENTRY_W4],
    );
    let eps = 1e-6f32.to_bits();
    for (tag, g, fl, m) in [
        ("ng-fw1-bf16", 6usize, 0xd3u32, 0u8),
        ("ng-fw4g-bf16", 24, 0xd3, 1),
        ("ng-fw4r-bf16", 6, 0xd3, 2),
        ("ng-fw1-f32", 6, 0x01, 0),
    ] {
        let key = NgFastKey {
            groups: g,
            eps_bits: eps,
            flags: fl,
            mode: m,
        };
        let (src, entry) = ng_fast_source(key);
        check_ze_extra(src, tag, true, &[entry]);
        check_fast_elf(src, tag);
    }
}

/// Verifies odd, even, and prompt lowering invariance across entries.
pub fn ng_invar_gate() {
    let b70 = b70_platform();
    let gdp_cfg = [
        (6u64, true, true),
        (6, false, true),
        (6, true, false),
        (24, true, true),
    ];
    for &(heads, gate_rsh, act_bf) in &gdp_cfg {
        let g = full_gdp_graph(heads, None, gate_rsh, false);
        let af = if act_bf { BF16_FORM } else { F32_FORM };
        let pins = Pins::all(BF16_FORM).activations(af).outputs(af);
        let mut dev = Device::default()
            .on(b70.clone())
            .pinned(pins)
            .with_compute(Compute::Bf16);
        let named = |rows| match rows * heads <= 256 {
            true => NG_ENTRY_W1,
            false => NG_ENTRY_W4,
        };
        for m in INVAR_ROWS {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower");
            let step = plan.steps.iter().find(|s| s.rule == NG_RULE).unwrap();
            assert_eq!(step.kernel.entry().as_ref(), named(m), "long args m={m}");
        }
        dev.knobs.parse(SHORT_ARGS).expect("knob");
        let p0 = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower");
        let first = step_sig(&p0, NG_RULE, false, None);
        for m in INVAR_ROWS.into_iter().chain([65, 256, 512, 2048]) {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower");
            assert_eq!(
                step_sig(&plan, NG_RULE, false, None),
                first,
                "ng flip h={heads} m={m}"
            );
            let step = plan.steps.iter().find(|s| s.rule == NG_RULE).unwrap();
            assert_eq!(step.launches()[0].args.len(), 4, "fast 32B args m={m}");
            let tag = match (
                m * heads <= 256,
                heads.is_multiple_of(4),
                m.is_multiple_of(4),
            ) {
                (true, _, _) => "fw1",
                (false, true, _) => "fw4g",
                (false, false, true) => "fw4r",
                _ => "fw1",
            };
            let ent = step.kernel.entry();
            assert!(
                ent.starts_with(&format!("intel_norm_gate_{tag}_")),
                "entry {ent} != {tag}"
            );
        }
    }
    let post_cfg = [
        (Act::Silu, false, true, 64u64),
        (Act::Sigmoid, true, false, 128),
        (Act::Silu, true, true, 32),
    ];
    for &(act, has_d, bf16, width) in &post_cfg {
        let g = ng_graph(6, width, act, has_d, bf16);
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let pins = Pins::default().activations(form).outputs(form);
        let mut dev = Device::default().on(b70.clone()).pinned(pins);
        dev.knobs.parse(SHORT_ARGS).expect("knob");
        let mk = |m: u64| (!(!has_d && width == 64)).then_some((1, m as u32));
        let p0 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let first = step_sig(&p0, NG_RULE, false, mk(1));
        for &m in &INVAR_ROWS[1..] {
            let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert_eq!(
                step_sig(&p, NG_RULE, false, mk(m)),
                first,
                "ng d={has_d} w={width} m={m}"
            );
        }
    }
}

/// Checks card plans lower to `intel_norm_gate` and keep outputs readable.
pub fn cases_readable() {
    for bf16 in [true, false] {
        let g = ng_card_graph(bf16);
        let want_dt = if bf16 { DType::Bf16 } else { DType::F32 };
        let want_fl = if bf16 { "_d3_" } else { "_01_" };
        for rows in CARD_ROWS.into_iter().chain([64]) {
            let long = ng_card_plan(&g, rows as u64, bf16, false);
            let step = long.steps.iter().find(|s| s.rule == NG_RULE).expect("ng");
            assert_eq!(step_u32_arg(step, 11), if bf16 { 0xd3 } else { 0x01 });
            assert!(slot_readable(&long, step.write), "ng unreadable m={rows}");
            let plan = ng_card_plan(&g, rows as u64, bf16, true);
            let step = plan.steps.iter().find(|s| s.rule == NG_RULE).expect("ng");
            assert_eq!(plan.inputs[0].form.dtype(), want_dt);
            assert_eq!(plan.inputs[1].form.dtype(), want_dt);
            assert_eq!(plan.weights[0].slot.form.dtype(), want_dt);
            assert_eq!(step.write.form.dtype(), want_dt);
            assert_eq!(step.launches()[0].args.len(), 4);
            let ent = step.kernel.entry();
            let pfx = if rows * 6 <= 256 {
                "intel_norm_gate_fw1_6_"
            } else {
                "intel_norm_gate_fw4r_6_"
            };
            assert!(ent.starts_with(pfx) && ent.contains(want_fl), "entry {ent}");
            assert!(slot_readable(&plan, step.write), "ng unreadable m={rows}");
        }
    }
}

/// Builds a Nano TP4 post-gate norm graph.
pub fn ng_card_graph(bf16: bool) -> Graph {
    ng_graph(6, 64, Act::Silu, false, bf16)
}

/// Lowers `g` at `rows` for the card, `short` with four arguments.
pub fn ng_card_plan(g: &Graph, rows: u64, bf16: bool, short: bool) -> Plan {
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let pins = Pins::all(form).activations(form).outputs(form);
    let mut dev = Device::default().on(b70_platform()).pinned(pins);
    if short {
        dev.knobs.parse(SHORT_ARGS).expect("knob");
    }
    lower(g, 0, &[(Rows, rows)], &dev).expect("lower ng card")
}

/// Generates Nano TP4 `(scan, gate, weight)` buffers for `rows`.
pub fn ng_card_data(rows: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let dim = 6 * 64;
    (
        gen_vec(rows * dim, 2.0, seed),
        gen_vec(rows * dim, 2.5, seed + 19),
        gen_vec(dim, 1.5, seed + 37),
    )
}

fn decode_words(ws: &[u32], bf: bool) -> Vec<f32> {
    if bf {
        ws.iter().map(|&w| bf2f(w as u16)).collect()
    } else {
        ws.iter().map(|&w| f32::from_bits(w)).collect()
    }
}

/// Compares host-C `norm_gate.kernel` against `tessera_interp` outputs.
pub fn check_interp(scan: &[f32], g: &[f32], w: &[f32], want: &[f32], bf16: bool) {
    let rows = scan.len() / 384;
    let mk = |is_bf| {
        let bits = if is_bf { 0x0d } else { 0x01 };
        let mut c = make_case("interp", bits, [rows, 6, 64, 64], 1.0, 0);
        (c.scan, c.g, c.w) = (scan.to_vec(), g.to_vec(), w.to_vec());
        c
    };
    let cases = if bf16 {
        vec![mk(true), mk(false)]
    } else {
        vec![mk(false)]
    };
    let out_words = run_ng_cases("ng-interp", &cases);
    let got = decode_words(&out_words[0], bf16);
    if bf16 {
        let want_bf: Vec<f32> = want.iter().map(|&v| round_bf16(v)).collect();
        check_bf16_ulps(&got, &want_bf, 1, "ng_interp_bf16");
        // Negative control: unrounded F32 flags diverge from BF16 storage.
        let un = decode_words(&out_words[1], false);
        assert!(
            un.iter()
                .zip(&want_bf)
                .any(|(&a, &b)| Bf16::from(a).0 != Bf16::from(b).0)
        );
    } else {
        verify_parity(&got, want, 1e-5).expect("norm_gate interp parity");
    }
}

/// One host-C execution vector for `intel_norm_gate`.
struct NgCase {
    name: String,
    use_w4: bool,
    dims: [usize; 4],
    eps: f32,
    flags: u32,
    scan: Vec<f32>,
    x: Vec<f32>,
    d: Vec<f32>,
    g: Vec<f32>,
    w: Vec<f32>,
}

impl NgCase {
    fn bit(&self, p: u32) -> bool {
        ((self.flags >> p) & 1) != 0
    }
    fn elems(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }
}

/// Emits one static C array in F32 or BF16.
fn emit_arr(drv: &mut String, name: &str, vals: &[f32], bf16: bool) {
    let ty = if bf16 { "ushort" } else { "uint" };
    let _ = write!(drv, "    static const {ty} {name}[] = {{");
    for (i, &v) in vals.iter().enumerate() {
        let bits = if bf16 {
            u32::from(f2bf(v))
        } else {
            v.to_bits()
        };
        let _ = write!(drv, "{}{bits}u", if i > 0 { "," } else { "" });
    }
    drv.push_str("};\n");
}

/// Compiles `norm_gate.kernel` for CPU and runs all cases.
fn run_ng_cases(tag: &str, cases: &[NgCase]) -> Vec<Vec<u32>> {
    let out_path = Path::new("/tmp").join(format!("tessera-idl-{tag}-{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let unit = format!("{CL_SHIM}{COMMON_KERNEL}\n{NG_KERNEL}");
    let mut drv = String::with_capacity(32768);
    drv.push_str(HOST_RT);
    drv.push_str(
        r#"extern void intel_norm_gate_w1(const void*,const void*,const void*,const void*,const void*,void*,float,uint,uint,uint,uint,uint);
extern void intel_norm_gate_w4(const void*,const void*,const void*,const void*,const void*,void*,float,uint,uint,uint,uint,uint);
static const void *g_scan,*g_x,*g_d,*g_g,*g_w; static void *g_out; static float g_eps; static uint g_rows,g_groups,g_width,g_hd,g_flags;
static void call_w1(void){ intel_norm_gate_w1(g_scan,g_x,g_d,g_g,g_w,g_out,g_eps,g_rows,g_groups,g_width,g_hd,g_flags); }
static void call_w4(void){ intel_norm_gate_w4(g_scan,g_x,g_d,g_g,g_w,g_out,g_eps,g_rows,g_groups,g_width,g_hd,g_flags); }
static void exec_ng(FILE *fp,int w4,const void *s,const void *x,const void *d,const void *g,const void *w,uint eb,uint rows,uint groups,uint width,uint hd,uint flags){
    uint elems=rows*groups*width, out_bf=(flags>>7u)&1u, words=((out_bf?elems*2u:elems*4u)+3u)/4u, guard=0xcafebabeu;
    uint *buf=(uint*)malloc((size_t)(words+2u)*4u); if(!buf) exit(3);
    for(uint i=0;i<words+2u;i++) buf[i]=guard;
    g_scan=s; g_x=x; g_d=d; g_g=g; g_w=w; g_out=buf+1; memcpy(&g_eps,&eb,4); g_rows=rows; g_groups=groups; g_width=width; g_hd=hd; g_flags=flags;
    uint sgs=w4?4u:1u, wgs=(rows*groups+sgs-1u)/sgs; run_grid(wgs,1u,w4?64:16,w4?call_w4:call_w1);
    if(buf[0]!=guard||buf[words+1u]!=guard) exit(4);
    if(out_bf){ const ushort *ys=(const ushort*)(buf+1); for(uint i=0;i<elems;i++){ uint wd=(uint)ys[i]; if(fwrite(&wd,4,1,fp)!=1) exit(5); } }
    else if(fwrite(buf+1,4,elems,fp)!=elems) exit(5);
    free(buf);
}
int main(void) {
"#,
    );
    let _ = writeln!(
        drv,
        "    FILE *fp = fopen(\"{}\", \"wb\"); if (!fp) return 6;",
        out_path.display()
    );
    for (i, c) in cases.iter().enumerate() {
        let [rows, groups, width, hd] = c.dims;
        emit_arr(&mut drv, &format!("s_{i}"), &c.scan, c.bit(4));
        emit_arr(&mut drv, &format!("g_{i}"), &c.g, c.bit(6));
        emit_arr(&mut drv, &format!("w_{i}"), &c.w, c.bit(1));
        let (xs, ds) = if c.bit(2) {
            emit_arr(&mut drv, &format!("x_{i}"), &c.x, c.bit(5));
            emit_arr(&mut drv, &format!("d_{i}"), &c.d, c.bit(3));
            (format!("x_{i}"), format!("d_{i}"))
        } else {
            (format!("s_{i}"), format!("w_{i}"))
        };
        let (w4, eb, fl) = (i32::from(c.use_w4), c.eps.to_bits(), c.flags);
        let _ = writeln!(
            drv,
            "    exec_ng(fp,{w4},s_{i},{xs},{ds},g_{i},w_{i},{eb}u,{rows}u,{groups}u,{width}u,{hd}u,{fl}u);"
        );
    }
    drv.push_str("    fclose(fp);\n    return 0;\n}\n");
    run_host_cl(tag, &[("ng", unit)], &drv);
    let raw = std::fs::read(&out_path).expect("read ng output");
    let _ = std::fs::remove_file(&out_path);
    let words: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect();
    let (mut out, mut off) = (Vec::with_capacity(cases.len()), 0usize);
    for c in cases {
        let n = c.elems();
        out.push(words[off..off + n].to_vec());
        off += n;
    }
    out
}

/// Exact Rust reference supporting arbitrary `head_dim` and BF16 skip inputs.
fn ref_case(c: &NgCase) -> Vec<f32> {
    let [rows, groups, width, head_dim] = c.dims;
    let (silu, w_bf, has_d, d_bf) = (c.bit(0), c.bit(1), c.bit(2), c.bit(3));
    let (s_bf, x_bf, g_bf, o_bf) = (c.bit(4), c.bit(5), c.bit(6), c.bit(7));
    let (dim, mut out) = (groups * width, vec![0.0f32; c.elems()]);
    let rd = |v, b| if b { round_bf16(v) } else { v };
    for r in 0..rows {
        for grp in 0..groups {
            let (g0, base) = (grp * width, r * dim + grp * width);
            let (mut buf, mut amax) = (Vec::with_capacity(width), 0.0f32);
            for j in 0..width {
                let mut yv = rd(c.scan[base + j], s_bf);
                if has_d {
                    yv += rd(c.x[base + j], x_bf) * rd(c.d[(g0 + j) / head_dim], d_bf);
                }
                let gv = rd(c.g[base + j], g_bf);
                let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                let gated = yv * if silu { gv * sig } else { sig };
                amax = amax.max(gated.abs());
                buf.push(gated);
            }
            let inv = if amax > 0.0 && (amax > 1e15 || amax < 1e-15) {
                let s = 1.0f32 / amax;
                let ms = buf.iter().map(|&v| (v * s) * (v * s)).sum::<f32>() / (width as f32);
                s / (ms + c.eps * s * s).sqrt()
            } else {
                let ms = buf.iter().map(|&v| v * v).sum::<f32>() / (width as f32);
                1.0f32 / (ms + c.eps).sqrt()
            };
            for j in 0..width {
                out[base + j] = rd(buf[j] * inv * rd(c.w[g0 + j], w_bf), o_bf);
            }
        }
    }
    out
}

/// Checks elementwise parity and returns error on NaN or drift.
fn verify_parity(got: &[f32], want: &[f32], tol: f32) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("len {} != {}", got.len(), want.len()));
    }
    let (mut worst, mut at) = (0.0f32, 0usize);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!("non-finite at {i}: got={g} want={w}"));
        }
        let err = (g - w).abs();
        if err > worst {
            (worst, at) = (err, i);
        }
    }
    if worst > tol {
        return Err(format!(
            "max_abs={worst} > {tol} at {at} ({} vs {})",
            got[at], want[at]
        ));
    }
    Ok(())
}

/// Helper building one synthetic parity case from bitmask `bits`.
fn make_case(name: &str, bits: u8, dims: [usize; 4], scale: f32, seed: u64) -> NgCase {
    let [rows, groups, width, head_dim] = dims;
    let b = |p: u8| ((bits >> p) & 1) != 0;
    let (has_d, dim, n) = (b(1), groups * width, rows * groups * width);
    let flags = u32::from(b(0))
        | (u32::from(b(3)) << 1)
        | (u32::from(has_d) << 2)
        | (u32::from(b(4)) << 3)
        | if b(2) { 0xf0 } else { 0 };
    NgCase {
        name: name.into(),
        use_w4: b(5),
        dims,
        eps: 1e-6,
        flags,
        scan: gen_vec(n, scale, seed),
        x: if has_d {
            gen_vec(n, scale, seed + 11)
        } else {
            Vec::new()
        },
        d: if has_d {
            gen_vec(dim / head_dim, 0.75, seed + 23)
        } else {
            Vec::new()
        },
        g: gen_vec(n, 2.5, seed + 37),
        w: gen_vec(dim, 1.5, seed + 53),
    }
}

/// Runs host-C parity, overflow rescale, row invariance, and negative controls.
pub fn ng_host_parity() {
    let specs: &[(&str, u8, [usize; 4], f32, u64)] = &[
        ("tp1_bf16_w1", 0x0d, [1, 24, 64, 64], 2.0, 1),
        ("tp4_bf16_w1", 0x0d, [1, 6, 64, 64], 2.0, 2),
        ("tp1_f32_w1", 0x01, [2, 24, 64, 64], 2.0, 3),
        ("tp4_sig_w4", 0x2c, [4, 6, 64, 64], 2.0, 4),
        ("mixed_wbf_f32", 0x09, [2, 6, 64, 64], 2.0, 5),
        ("w128_f32_w1", 0x01, [2, 6, 128, 128], 2.0, 6),
        ("w192_bf16_w4", 0x2c, [2, 4, 192, 192], 2.0, 7),
        ("w32_tail_f32", 0x01, [2, 6, 32, 32], 2.0, 8),
        ("skip_d_f32", 0x03, [2, 6, 64, 64], 2.0, 9),
        ("skip_d_subhd_bf16", 0x3f, [2, 4, 128, 64], 2.0, 10),
        ("huge_64_amax", 0x01, [1, 6, 64, 64], 1e20, 11),
        ("huge_128_amax", 0x21, [1, 4, 128, 128], 1e20, 12),
        ("near_zero_64", 0x01, [1, 6, 64, 64], 1e-16, 14),
    ];
    let mut cases: Vec<NgCase> = specs
        .iter()
        .map(|&(nm, b, d, sc, sd)| make_case(nm, b, d, sc, sd))
        .collect();
    // Near-zero case with zero eps exercises underflow rescale path.
    let mut tiny = make_case("tiny_64_amax", 0x01, [1, 6, 64, 64], 1e-20, 13);
    tiny.eps = 0.0;
    cases.push(tiny);
    // Bit-exact row-0 invariance across batch sizes and entries.
    let (row_counts, inv_start) = ([1usize, 2, 4, 5, 8, 16], cases.len());
    for &(bf16, groups, width) in &[(true, 24usize, 64usize), (false, 6, 64), (true, 6, 128)] {
        let dim = groups * width;
        let (s0, g0, w) = (
            gen_vec(dim, 2.0, 701 + dim as u64),
            gen_vec(dim, 2.5, 809 + dim as u64),
            gen_vec(dim, 1.5, 907 + dim as u64),
        );
        for &rows in &row_counts {
            let (mut scan, mut g) = (s0.clone(), g0.clone());
            for r in 1..rows {
                scan.extend(gen_vec(dim, 2.0, 1000 + (r * 31) as u64));
                g.extend(gen_vec(dim, 2.5, 2000 + (r * 47) as u64));
            }
            let bits =
                0x01 | if bf16 { 0x0c } else { 0 } | if rows * groups > 256 { 0x20 } else { 0 };
            let mut c = make_case(
                &format!("inv_{groups}_{width}_{rows}"),
                bits,
                [rows, groups, width, width],
                2.0,
                1,
            );
            (c.scan, c.g, c.w) = (scan, g, w.clone());
            cases.push(c);
        }
    }
    // Perturb one input in row 0 to verify invariance breaks.
    let inv_neg_idx = cases.len();
    let mut bad = make_case("inv_neg", 0x2d, [16, 24, 64, 64], 2.0, 50);
    bad.scan[..1536].copy_from_slice(&cases[inv_start].scan[..1536]);
    bad.g[..1536].copy_from_slice(&cases[inv_start].g[..1536]);
    bad.w.copy_from_slice(&cases[inv_start].w);
    bad.scan[7] += 1.5;
    cases.push(bad);
    // Strict parity negative control: corrupt 1 element in F32 case.
    let neg_idx = cases.len();
    cases.push(make_case("neg_clean", 0x01, [2, 6, 64, 64], 2.0, 99));
    let mut corrupt = make_case("neg_corrupt", 0x01, [2, 6, 64, 64], 2.0, 99);
    corrupt.scan[19] += 0.5;
    cases.push(corrupt);
    let outputs = run_ng_cases("ng-parity", &cases);
    for (i, (c, words)) in cases.iter().zip(&outputs).enumerate() {
        if i == neg_idx + 1 {
            continue;
        }
        let got = decode_words(words, c.bit(7));
        let tol = if c.bit(7) { 1e-2 } else { 1e-5 };
        verify_parity(&got, &ref_case(c), tol).unwrap_or_else(|e| panic!("case {}: {e}", c.name));
    }
    // Assert bit-for-bit identical row 0 across all tested batch sizes.
    let mut cur = inv_start;
    let first_ref = outputs[cur][..1536].to_vec();
    for &(groups, width) in &[(24usize, 64usize), (6, 64), (6, 128)] {
        let dim = groups * width;
        for r in 1..row_counts.len() {
            assert_eq!(
                &outputs[cur + r][..dim],
                &outputs[cur][..dim],
                "row0 g={groups} w={width}"
            );
        }
        cur += row_counts.len();
    }
    assert_ne!(&outputs[inv_neg_idx][..1536], first_ref.as_slice());
    assert!(
        verify_parity(
            &decode_words(&outputs[neg_idx + 1], false),
            &ref_case(&cases[neg_idx]),
            1e-5
        )
        .is_err()
    );
    ng_extreme_edges();
}

/// Proves fast 32-byte-arg paths match general `norm_gate` bit-for-bit.
pub fn ng_v4_bit_exact() {
    let eps = 1e-6f32.to_bits();
    let specs: &[(&str, usize, u32, u32, u8)] = &[
        ("f_w1_6_bf", 6, eps, 0xd3, 0),
        ("f_w4r_6_bf", 6, eps, 0xd3, 2),
        ("f_w1_24_bf", 24, eps, 0xd3, 0),
        ("f_w4g_24_bf", 24, eps, 0xd3, 1),
        ("f_w1_6_f32", 6, eps, 0x01, 0),
        ("f_w4r_6_f32", 6, eps, 0x01, 2),
        ("f_w1_6_sig", 6, eps, 0xd2, 0),
        ("f_w4r_6_sig", 6, eps, 0x00, 2),
        ("f_w1_6_zero", 6, 0u32, 0x01, 0),
    ];
    let mut units = vec![("ng_gen", format!("{CL_SHIM}{COMMON_KERNEL}\n{NG_KERNEL}"))];
    for &(sym, groups, eps_bits, flags, mode) in specs {
        let (src, entry) = ng_fast_source(NgFastKey {
            groups,
            eps_bits,
            flags,
            mode,
        });
        units.push((sym, format!("{CL_SHIM}#define {entry} {sym}\n{src}")));
    }
    let mut drv = String::from(HOST_RT);
    drv.push_str(
        r#"typedef void (*ng_fn)(const void*,const void*,const void*,void*);
#define DGEN(N) extern void N(const void*,const void*,const void*,const void*,const void*,void*,float,uint,uint,uint,uint,uint);
#define DFST(N) extern void N(const void*,const void*,const void*,void*);
DGEN(intel_norm_gate_w1) DGEN(intel_norm_gate_w4)
DFST(f_w1_6_bf) DFST(f_w4r_6_bf) DFST(f_w1_24_bf) DFST(f_w4g_24_bf) DFST(f_w1_6_f32) DFST(f_w4r_6_f32) DFST(f_w1_6_sig) DFST(f_w4r_6_sig) DFST(f_w1_6_zero)
static const void *gs_s,*gs_g,*gs_w; static void *gs_o; static float gs_eps; static uint gs_r,gs_gr,gs_fl; static ng_fn gs_fn;
static void th_g1(void){ intel_norm_gate_w1(gs_s,gs_s,gs_w,gs_g,gs_w,gs_o,gs_eps,gs_r,gs_gr,64u,64u,gs_fl); }
static void th_g4(void){ intel_norm_gate_w4(gs_s,gs_s,gs_w,gs_g,gs_w,gs_o,gs_eps,gs_r,gs_gr,64u,64u,gs_fl); }
static void th_f(void){ gs_fn(gs_s,gs_g,gs_w,gs_o); }
static ushort f2b_h(float x){ uint b; memcpy(&b,&x,4); return (b&0x7fffffffu)>0x7f800000u?(ushort)((b>>16u)|0x40u):(ushort)((b+0x7fffu+((b>>16u)&1u))>>16u); }
static int chk(ng_fn fn,uint m,uint r,uint g,uint fl,float eps,float sc,uint sd){
    uint el=r*g*64u, wl=g*64u, yb=(fl>>4)&1u, gb=(fl>>6)&1u, wb=(fl>>1)&1u, obf=(fl>>7)&1u, gm=0xcafebabeu;
    size_t ob=(size_t)el*(obf?2ULL:4ULL);
    void *ys=malloc((size_t)el*(yb?2ULL:4ULL)), *gs=malloc((size_t)el*(gb?2ULL:4ULL)), *ws=malloc((size_t)wl*(wb?2ULL:4ULL));
    uchar *og=(uchar*)malloc(ob+16ULL), *of=(uchar*)malloc(ob+16ULL);
    unsigned long long rng=(unsigned long long)sd*6364136223846793005ULL+17ULL;
    for(uint i=0;i<el;i++){
        rng=rng*6364136223846793005ULL+1ULL; float v=(-1.f+((float)((uint)(rng>>40))/16777216.f)*2.f)*sc;
        if(yb)((ushort*)ys)[i]=f2b_h(v); else ((float*)ys)[i]=v;
        rng=rng*6364136223846793005ULL+1ULL; float gv=-2.5f+((float)((uint)(rng>>40))/16777216.f)*5.f;
        if(gb)((ushort*)gs)[i]=f2b_h(gv); else ((float*)gs)[i]=gv;
    }
    for(uint i=0;i<wl;i++){ rng=rng*6364136223846793005ULL+1ULL; float wv=-1.5f+((float)((uint)(rng>>40))/16777216.f)*3.f; if(wb)((ushort*)ws)[i]=f2b_h(wv); else ((float*)ws)[i]=wv; }
    memset(og,0x3c,ob+16ULL); memset(of,0x5a,ob+16ULL);
    for(int k=0;k<4;k++){ memcpy(og+ob+(size_t)k*4ULL,&gm,4); memcpy(of+ob+(size_t)k*4ULL,&gm,4); }
    gs_s=ys; gs_g=gs; gs_w=ws; gs_eps=eps; gs_r=r; gs_gr=g; gs_fl=fl; gs_fn=fn;
    gs_o=og; uint sgs=m?4u:1u; run_grid((r*g+sgs-1u)/sgs,1u,sgs*16u,m?th_g4:th_g1);
    gs_o=of; uint gx=(m==1u)?(g/4u):g, gy=(m==2u)?(r/4u):r; run_grid(gx,gy,m?64:16,th_f);
    int fail=memcmp(og,of,ob)?1:0;
    for(int k=0;k<4;k++){ uint u,v; memcpy(&u,og+ob+(size_t)k*4ULL,4); memcpy(&v,of+ob+(size_t)k*4ULL,4); if(u!=gm||v!=gm) fail=2; }
    if(!fail && sd==1u){ ((uchar*)ys)[3]^=0x40u; run_grid(gx,gy,m?64:16,th_f); if(!memcmp(og,of,ob)) fail=3; }
    free(ys); free(gs); free(ws); free(og); free(of); return fail;
}
static int chk_snan(void){
    float y[384], g[384], w[384], og[384], of[384]; uint sb=0x7f800001u; float sn; memcpy(&sn,&sb,4);
    for(uint l=0;l<64u;l++){
        for(uint i=0;i<384u;i++){ y[i]=1.f; g[i]=.5f; w[i]=1.25f; }
        y[128u+l]=sn; gs_s=y; gs_g=g; gs_w=w; gs_eps=1e-6f; gs_r=1u; gs_gr=6u; gs_fl=1u; gs_fn=f_w1_6_f32;
        gs_o=og; run_grid(6u,1u,16,th_g1); gs_o=of; run_grid(6u,1u,16,th_f);
        for(uint j=0;j<64u;j++) if(!isnan(of[128u+j])||!isnan(og[128u+j])) return 1;
        if(memcmp(og,of,512u)||memcmp(og+192u,of+192u,768u)) return 2;
    }
    ushort yb[1536], gb[1536], wb[384], obg[1536], obf[1536];
    for(uint l=0;l<64u;l+=7u){
        for(uint i=0;i<1536u;i++){ yb[i]=0x3f80u; gb[i]=0x3f00u; } for(uint i=0;i<384u;i++) wb[i]=0x3fa0u;
        yb[22u*64u+l]=0x7fc0u; gs_s=yb; gs_g=gb; gs_w=wb; gs_eps=1e-6f; gs_r=4u; gs_gr=6u; gs_fl=0xd3u; gs_fn=f_w4r_6_bf;
        gs_o=obg; run_grid(6u,1u,64,th_g4); gs_o=obf; run_grid(6u,1u,64,th_f);
        if(memcmp(obg,obf,sizeof(obg))) return 4;
        for(uint j=0;j<64u;j++) if((obf[22u*64u+j]&0x7fffu)<=0x7f80u) return 5;
    }
    return 0;
}
int main(void){
    const uint rs[11]={1u,2u,3u,4u,5u,7u,8u,15u,16u,43u,64u};
    for(int i=0;i<11;i++){
        uint r=rs[i];
        if(chk(f_w1_6_bf,0u,r,6u,0xd3u,1e-6f,2.f,(uint)(i+1))||chk(f_w1_6_f32,0u,r,6u,1u,1e-6f,2.f,(uint)(i+20))) return 1;
        if(chk(f_w1_24_bf,0u,r,24u,0xd3u,1e-6f,2.f,(uint)(i+40))||chk(f_w4g_24_bf,1u,r,24u,0xd3u,1e-6f,2.f,(uint)(i+60))) return 2;
        if(!(r&3u)&&(chk(f_w4r_6_bf,2u,r,6u,0xd3u,1e-6f,2.f,(uint)(i+80))||chk(f_w4r_6_f32,2u,r,6u,1u,1e-6f,2.f,(uint)(i+100))||chk(f_w4r_6_sig,2u,r,6u,0u,1e-6f,2.f,(uint)(i+120)))) return 3;
    }
    if(chk(f_w1_6_sig,0u,5u,6u,0xd2u,1e-6f,2.f,150u)||chk(f_w1_6_f32,0u,2u,6u,1u,1e-6f,1e20f,151u)||chk(f_w1_6_zero,0u,2u,6u,1u,0.f,1e-20f,152u)) return 4;
    return chk_snan()?5:0;
}
"#,
    );
    run_host_cl("ng_v4_exact", &units, &drv);
}

/// Checks NaN, Inf, and BF16 rounding edge cases in `norm_gate.kernel`.
fn ng_extreme_edges() {
    let mk = |nm, w, w4, obf| {
        let mut c = make_case(nm, if w4 { 0x20 } else { 0 }, [1, 1, w, w], 1.0, 1);
        c.flags |= u32::from(obf) << 7;
        (c.scan, c.g, c.w) = (vec![1.0; w], vec![0.0; w], vec![1.0; w]);
        c
    };
    let mut edges: Vec<_> = [(64, false, false), (128, true, false), (64, false, true)]
        .into_iter()
        .map(|(w, w4, obf)| {
            let mut c = mk("nan", w, w4, obf);
            c.scan[w - 7] = f32::from_bits(0xffff_ffff);
            c
        })
        .collect();
    let mut inf_c = mk("inf", 64, false, false);
    inf_c.scan[17] = f32::INFINITY;
    edges.push(inf_c);
    let probes = [
        0x3f80_8000u32,
        0x3f81_8000,
        0xbf80_8000,
        0xbf81_8000,
        0x7f7f_0000,
        0x7f7f_c000,
        0xff7f_c000,
        0x7f80_0001,
    ];
    let mut bf_c = mk("bf_probe", 64, false, true);
    (bf_c.eps, bf_c.g) = (0.0, vec![100.0; 64]);
    bf_c.w = (0..64).map(|i| f32::from_bits(probes[i % 8])).collect();
    edges.push(bf_c);
    let outs = run_ng_cases("ng-edges", &edges);
    for (idx, out) in outs[..3].iter().enumerate() {
        assert!(
            decode_words(out, edges[idx].bit(7))
                .iter()
                .all(|v| v.is_nan()),
            "NaN {idx}"
        );
    }
    for (i, &u) in outs[3].iter().enumerate() {
        let v = f32::from_bits(u);
        assert!(if i == 17 { v.is_nan() } else { v == 0.0 }, "inf {i}={v}");
    }
    for (i, &u) in outs[4].iter().enumerate() {
        assert_eq!(u as u16, Bf16::from(f32::from_bits(probes[i % 8])).0);
    }
}
