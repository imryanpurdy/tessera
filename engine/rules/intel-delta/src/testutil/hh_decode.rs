//! Lowering, ocloc, parity, and row-invariance tests for `intel_delta_hh_decode`.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{
    DType, Delta, Dim, DimExpr, Entry, EntryKind, Graph, Op, Output, Port, Role, Row, Stage,
    TensorType,
};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{
    Backend, COMMIT, Compute, Device, Knobs, PEEK, Pins, Plan, Recipe, Source, Step, lower,
};
use tessera_testkit::graphs::push_node;
use tessera_testkit::{cosine_f32, max_abs_diff};

use super::gdp_gates::full_gdp_graph;
use super::hh_four::card_platform;
use super::{
    CARD_ROWS, CL_SHIM, DeltaRefIn, DeltaRefSpec, HOST_RT, INVAR_ROWS, b70_platform,
    check_ze_extra, f2bf, gen_vec, other_platform, ref_delta_bf, ref_delta_hh_rows, run_host_cl,
    slot_readable, step_sig, ze_fields,
};
use crate::common::{DELTA_HH_KILL, hh_allowed};
use crate::hh_decode::{
    ENTRY_64, ENTRY_128, HhDecKey, hh_dec_slm_bytes, hh_dec_source, pack_qk_bf,
};
use crate::hh_four::FOURS;

const RULE: &str = "intel_delta_hh_decode";
const GUARD_MAGIC: u32 = 0x5a5a_a5a5;
const MAX_HOT_TEXT: usize = 17 * 1024;
const STD_SIG: &str = "(const void*,const void*,const void*,const void*,const void*,const uint*,const uint*,float*,void*,uint)";
const COM_SIG: &str =
    "(const void*,const void*,const void*,const void*,const uint*,const uint*,float*,uint)";

/// Builds a ragged 3-HH delta graph with optional Q/K norm.
fn hh_graph(sh: [u64; 5], io_bf16: bool, qk_norm: bool) -> Graph {
    let [seqs, heads, kv_heads, dk, dv] = sh;
    let dt = if io_bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ]);
    let [r, h, kh, dke, dve] = [Rows, Heads, KvHeads, HeadDim, Hidden].map(DimExpr::from);
    let hhe = DimExpr::Const(3);
    let q_ty = TensorType::new(vec![r.clone(), kh.clone(), dke.clone()], dt);
    let k_ty = TensorType::new(vec![r.clone(), kh, hhe.clone(), dke], dt);
    let u_ty = TensorType::new(vec![r.clone()], DType::U32);
    let in_tys = [
        (Role::Tokens, q_ty.clone()),
        (Role::Tokens, k_ty.clone()),
        (
            Role::Tokens,
            TensorType::new(vec![r.clone(), h.clone(), hhe.clone(), dve.clone()], dt),
        ),
        (
            Role::Tokens,
            TensorType::new(vec![r.clone(), h.clone()], DType::F32),
        ),
        (
            Role::Tokens,
            TensorType::new(vec![r.clone(), h.clone(), hhe], DType::F32),
        ),
        (Role::Slots, u_ty.clone()),
        (Role::Positions, u_ty),
    ];
    let (mut ids, mut ports) = (Vec::with_capacity(7), Vec::with_capacity(7));
    for (p, (role, ty)) in in_tys.into_iter().enumerate() {
        let op = Op::Input {
            entry: 0,
            port: p as u32,
        };
        ids.push(push_node(&mut g, op, vec![], ty.clone()));
        ports.push(Port { role, ty });
    }
    let (mut q_id, mut k_id) = (ids[0], ids[1]);
    if qk_norm {
        let rms = Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }]));
        let sc = |v: f32| Op::Row(Row(vec![Stage::Scale(v)]));
        q_id = push_node(&mut g, rms.clone(), vec![q_id], q_ty.clone());
        q_id = push_node(&mut g, sc((dk as f32).sqrt().recip()), vec![q_id], q_ty);
        k_id = push_node(&mut g, rms, vec![k_id], k_ty.clone());
        k_id = push_node(&mut g, sc((2.0 / dk as f32).sqrt()), vec![k_id], k_ty);
    }
    g.kept
        .push(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let op = Op::Delta(Delta {
        scale: (dk as f32).sqrt().recip(),
        state: Some(0),
        tree: false,
        householder: 3,
    });
    let out = push_node(
        &mut g,
        op,
        vec![q_id, k_id, ids[2], ids[3], ids[4], ids[5], ids[6]],
        TensorType::new(vec![r, h, dve], dt),
    );
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ports,
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

pub(super) fn lower_hh(
    plat: &Platform,
    g: &Graph,
    dims: &[(tessera_graph::DimName, u64)],
    io_bf16: bool,
    compute: Compute,
    knob: Option<&str>,
) -> Plan {
    let f = if io_bf16 { BF16_FORM } else { F32_FORM };
    let mut knobs = Knobs::default();
    for spec in knob.unwrap_or_default().split_whitespace() {
        knobs
            .parse(spec)
            .unwrap_or_else(|e| panic!("knob {spec}: {e}"));
    }
    let recipe = Recipe {
        pins: Pins::default().activations(f).outputs(f),
        shape: knobs,
        ..Recipe::default()
    };
    let dev = Device::default()
        .on(plat.clone())
        .with(&recipe)
        .with_compute(compute);
    lower(g, 0, dims, &dev).expect("lower")
}

fn plan_rules(plan: &Plan) -> Vec<String> {
    plan.steps.iter().map(|s| s.rule.to_string()).collect()
}

fn step_src(step: &Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Intel],
        Source::Made(_) => panic!("expected fixed Intel source"),
    }
}

fn check_defs(src: &str, pairs: &[(&str, &str)]) {
    for &(name, val) in pairs {
        let pat = format!("#define {name} {val}\n");
        assert!(src.contains(&pat), "missing {pat:?} in header");
    }
}

pub(super) fn key_from_spec(
    sp: DeltaRefSpec,
    tier: u8,
    commit: bool,
    qk_bf: [bool; 4],
) -> HhDecKey {
    let (qn, kn, one) = (sp.q_norm && !commit, sp.k_norm, 1.0f32.to_bits());
    let on = [qn, qn, kn, kn];
    let mask = pack_qk_bf([0, 1, 2, 3].map(|i| on[i] && qk_bf[i]));
    HhDecKey {
        dk128: sp.key_width == 128,
        tier,
        commit,
        keep_write: sp.keep_write || commit,
        io_flags: sp.io_flags & if commit { 0b01_1110 } else { 0x3f },
        q_norm: qn,
        k_norm: kn,
        qk_bf: mask,
        householder: sp.householder as u8,
        seqs: sp.seqs as u32,
        heads: sp.heads as u32,
        kv_heads: sp.kv_heads as u32,
        width: sp.width as u32,
        scale_bits: if commit { 0 } else { sp.scale.to_bits() },
        q_eps_bits: if qn { sp.q_eps.to_bits() } else { 0 },
        q_scale_bits: if qn { sp.q_scale.to_bits() } else { one },
        k_eps_bits: if kn { sp.k_eps.to_bits() } else { 0 },
        k_scale_bits: if kn { sp.k_scale.to_bits() } else { one },
    }
}

fn emit_decl(drv: &mut String, sym: &str, commit: bool) {
    let (sig, args) = if commit {
        (COM_SIG, "g_k,g_v,g_d,g_r,g_sl,g_po,g_st,g_rows")
    } else {
        (STD_SIG, "g_q,g_k,g_v,g_d,g_r,g_sl,g_po,g_st,g_out,g_rows")
    };
    let _ = writeln!(
        drv,
        "extern void hh_{sym}{sig};\nstatic void th_{sym}(void) {{ hh_{sym}({args}); }}"
    );
}

/// Texts by symbol, for `run_units`.
pub(super) type Units = Vec<(String, String)>;

/// Adds the text of `key`, and `th_<sym>` launches it.
pub(super) fn add_text(drv: &mut String, units: &mut Units, key: HhDecKey, sym: &str) {
    let entry = if key.dk128 { ENTRY_128 } else { ENTRY_64 };
    let own = format!("#define HH_ENTRY hh_{sym}");
    let text = hh_dec_source(key).replace(&format!("#define HH_ENTRY {entry}"), &own);
    units.push((sym.into(), format!("{CL_SHIM}\n{text}")));
    emit_decl(drv, sym, key.commit);
}

/// Links `units` with a driver and runs it.
pub(super) fn run_units(tag: &str, units: &Units, drv: &str) {
    let refs: Vec<_> = units.iter().map(|(k, v)| (&**k, v.clone())).collect();
    run_host_cl(tag, &refs, drv);
}

/// Checks B70 selection, Q/K norm peeling, keep modes, and fallbacks.
pub fn hh_lower_gate() {
    let (b70, other) = (b70_platform(), other_platform());
    for &(heads, kv, dk, dv, entry) in &[
        (24u64, 12u64, 128u64, 64u64, ENTRY_128),
        (6, 3, 128, 64, ENTRY_128),
        (6, 3, 64, 40, ENTRY_64),
    ] {
        for io_bf16 in [true, false] {
            for qk_norm in [false, true] {
                let g = hh_graph([4, heads, kv, dk, dv], io_bf16, qk_norm);
                for &(rows, want_tier, tnum) in &[(1u64, "0", 0u8), (4, "1", 1), (16, "2", 2)] {
                    let plan = lower_hh(&b70, &g, &[(Rows, rows)], io_bf16, Compute::Bf16, None);
                    let step = plan.steps.iter().find(|s| s.rule == RULE).expect("hh step");
                    assert_eq!(step.kernel.entry().as_ref(), entry);
                    if qk_norm {
                        assert!(
                            !plan_rules(&plan)
                                .iter()
                                .any(|r| r.contains("rms") || r.contains("scale"))
                        );
                    }
                    assert_eq!(step.launches()[0].args.len(), 10);
                    check_defs(
                        step_src(step),
                        &[
                            ("HH_TIER", want_tier),
                            ("HH_COMMIT", "0"),
                            ("HH_KEEP_WRITE", "1"),
                        ],
                    );
                    assert_eq!(
                        step.kernel.needs().group_bytes,
                        hh_dec_slm_bytes(dk == 128, tnum, false, 3)
                    );
                }
            }
        }
    }
    let g_mode = hh_graph([4, 6, 3, 128, 64], true, true);
    let one = [(Rows, 1), (PEEK, 1)];
    let pk1 = lower_hh(&b70, &g_mode, &one, true, Compute::Bf16, None);
    let st1: Vec<_> = pk1.steps.iter().filter(|s| s.rule == RULE).collect();
    assert_eq!(st1.len(), 2);
    check_defs(
        step_src(st1[0]),
        &[("HH_TIER", "0"), ("HH_COMMIT", "0"), ("HH_KEEP_WRITE", "0")],
    );
    check_defs(
        step_src(st1[1]),
        &[("HH_TIER", "1"), ("HH_COMMIT", "1"), ("HH_KEEP_WRITE", "1")],
    );
    assert_eq!(st1[0].launches()[0].args.len(), 10);
    assert_eq!(
        (
            st1[1].launches()[0].args.len(),
            st1[1].kernel.needs().group_bytes
        ),
        (8, 7488)
    );
    for dims in [
        vec![(Rows, 4)],
        vec![(Rows, 4), (PEEK, 1)],
        vec![(Rows, 4), (COMMIT, 1)],
    ] {
        let plan = lower_hh(&b70, &g_mode, &dims, true, Compute::Bf16, None);
        assert!(
            plan.steps.iter().any(|s| s.rule == RULE),
            "{dims:?}: {:?}",
            plan_rules(&plan)
        );
    }
    let g_plain = hh_graph([4, 6, 3, 128, 64], false, false);
    for (plat, rows, knob, want_hh) in [
        (&other, 4u64, None, false),
        (&b70, 4, Some("intel_delta_hh:on=0"), false),
        (&b70, 8, Some("intel_delta_hh:dec_max_rows=8"), true),
        (&b70, 9, Some("intel_delta_hh:dec_max_rows=8"), false),
    ] {
        let p = lower_hh(plat, &g_plain, &[(Rows, rows)], false, Compute::Exact, knob);
        assert_eq!(
            p.steps.iter().any(|s| s.rule == RULE),
            want_hh,
            "{knob:?} r={rows}"
        );
        if !want_hh {
            assert!(p.steps.iter().any(|s| s.rule == "delta"));
        }
    }
    let g_big = hh_graph([1u64 << 28, 6, 3, 128, 64], false, false);
    let dev_big = Device::default()
        .on(b70.clone())
        .with_compute(Compute::Exact);
    assert!(
        lower(&g_big, 0, &[(Rows, 1)], &dev_big)
            .map(|p| !p.steps.iter().any(|s| s.rule == RULE))
            .unwrap_or(true)
    );
    // Exposing normalized Q keeps it unpeeled while private K peels.
    let mut g_pub = hh_graph([2, 6, 3, 128, 64], true, true);
    g_pub.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: tessera_graph::NodeId(8),
    });
    let pub_plan = lower_hh(&b70, &g_pub, &[(Rows, 2)], true, Compute::Bf16, None);
    let pub_step = pub_plan.steps.iter().find(|s| s.rule == RULE).expect("hh");
    check_defs(
        step_src(pub_step),
        &[
            ("HH_Q_NORM", "0"),
            ("HH_K_NORM", "1"),
            ("HH_K_RMS_BF", "1"),
            ("HH_K_SC_BF", "1"),
        ],
    );
    let exe = std::env::current_exe().expect("current test exe");
    let status = Command::new(exe)
        .args(["--exact", "hh_kill_probe", "--nocapture"])
        .env(DELTA_HH_KILL, "1")
        .status()
        .expect("spawn kill probe");
    assert!(status.success(), "kill probe failed with {status}");
}

/// Child-process check verifying `TESSERA_DISABLE_INTEL_DELTA_HH=1`.
pub fn hh_kill_probe() {
    if hh_allowed() {
        return;
    }
    let b70 = b70_platform();
    let g = hh_card_graph(false, false);
    let plan = lower_hh(&b70, &g, &[(Rows, 4)], false, Compute::Exact, None);
    assert!(
        !plan.steps.iter().any(|s| s.rule == RULE) && plan.steps.iter().any(|s| s.rule == "delta"),
        "kill switch must disable {RULE}: {:?}",
        plan_rules(&plan)
    );
}

fn check_ocloc_variant(tag: &str, key: HhDecKey) {
    let entry = if key.dk128 { ENTRY_128 } else { ENTRY_64 };
    let src = hh_dec_source(key);
    check_ze_extra(src, tag, key.tier == 0, &[entry]);
    let want_slm = key.slm_bytes();
    let base = Path::new("/tmp").join(format!("tessera-idl-sz-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir sz dir");
    let (cl, out) = (base.join("k.cl"), base.join("k"));
    std::fs::write(&cl, src).expect("write cl");
    let mut cmd = Command::new("ocloc");
    cmd.args(["compile", "-file"])
        .arg(&cl)
        .args(["-device", "0xe223", "-output"])
        .arg(&out);
    let Ok(res) = cmd.args(["-output_no_suffix", "-options", ""]).output() else {
        let _ = std::fs::remove_dir_all(&base);
        return;
    };
    assert!(res.status.success(), "{tag}: ocloc failed");
    let bin = base.join("k.bin");
    let relf = |a: &[&str]| Command::new("readelf").args(a).arg(&bin).output().ok();
    if let Some(o) = relf(&["-SW"]) {
        let txt = String::from_utf8_lossy(&o.stdout);
        let bytes = txt
            .lines()
            .filter(|l| l.contains(".text."))
            .filter_map(|l| {
                let t: Vec<&str> = l.split_whitespace().collect();
                usize::from_str_radix(t.get(t.iter().position(|&x| x == "PROGBITS")? + 3)?, 16).ok()
            })
            .next()
            .unwrap_or(0);
        assert!(
            bytes > 0 && bytes <= MAX_HOT_TEXT,
            "{tag}: .text {bytes}B > {MAX_HOT_TEXT}B"
        );
    }
    if let Some(o) = relf(&["-p", ".ze_info"]) {
        let info = String::from_utf8_lossy(&o.stdout);
        let slm = ze_fields(&info, "slm_size:")
            .into_iter()
            .next()
            .unwrap_or(0);
        assert_eq!(slm, want_slm, "{tag}: slm mismatch");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// Checks `ocloc -device 0xe223` compiles all tiers cleanly under limits.
pub fn hh_ocloc_gate() {
    let mut nano = nano_spec(4, true);
    nano.io_flags = 0x27;
    let mut peek = nano;
    peek.keep_write = false;
    let f32 = DeltaRefSpec {
        io_flags: 0,
        q_norm: false,
        k_norm: false,
        ..nano
    };
    let dk64 = base_spec(64, 40, 3, 0x27, true);
    for (tag, sp, tier, comm, bf) in [
        ("hh_nano_t0", nano, 0u8, false, [true; 4]),
        ("hh_nano_t1_pk", peek, 1, false, [true; 4]),
        ("hh_nano_t1_cm", nano, 1, true, [true; 4]),
        ("hh_nano_t1_st", nano, 1, false, [true; 4]),
        ("hh_nano_t2_st", nano, 2, false, [true; 4]),
        ("hh_nano_t2_cm", nano, 2, true, [true; 4]),
        ("hh_f32_t0", f32, 0, false, [false; 4]),
        ("hh_dk64_t2", dk64, 2, false, [true; 4]),
    ] {
        check_ocloc_variant(tag, key_from_spec(sp, tier, comm, bf));
    }
}

/// Checks odd/even invariance below 64 rows under default knobs.
pub fn hh_invar_gate() {
    let b70 = b70_platform();
    for &(heads, act_bf) in &[(6u64, true), (6, false), (24, true)] {
        let g = full_gdp_graph(heads, None, true, false);
        let af = if act_bf { BF16_FORM } else { F32_FORM };
        let pins = Pins::all(BF16_FORM).activations(af).outputs(af);
        let dev = Device::default()
            .on(card_platform())
            .pinned(pins)
            .with_compute(Compute::Bf16);
        let first = step_sig(
            &lower(&g, 0, &[(Rows, INVAR_ROWS[0])], &dev).expect("lower"),
            RULE,
            true,
            Some((0, INVAR_ROWS[0] as u32)),
        );
        for &m in INVAR_ROWS[1..].iter().filter(|&&m| m < 64) {
            let sig = step_sig(
                &lower(&g, 0, &[(Rows, m)], &dev).expect("lower"),
                RULE,
                true,
                Some((0, m as u32)),
            );
            assert_eq!(sig, first, "hh flip h={heads} bf={act_bf} m={m}");
        }
        // From 64 rows on, stored rows are added by four.
        for m in [64, 65] {
            let p = lower(&g, 0, &[(Rows, m)], &dev).expect("lower a run");
            let names: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(names.contains(&FOURS), "h={heads} m={m}: {names:?}");
        }
    }
    // PEEK emits Peeks and Commits twins staying fused past 64.
    let gm = hh_card_graph(true, true);
    let hi_rows = [
        1u64, 2, 3, 4, 5, 6, 7, 8, 15, 16, 32, 33, 41, 63, 64, 65, 80, 128,
    ];
    let lo = |d: &[(tessera_graph::DimName, u64)], c| lower_hh(&b70, &gm, d, true, c, None);
    let first = step_sig(
        &lo(&[(Rows, 1), (PEEK, 1)], Compute::Bf16),
        RULE,
        true,
        Some((0, 1)),
    );
    for &m in &hi_rows {
        let p = lo(&[(Rows, m), (PEEK, 1)], Compute::Bf16);
        assert_eq!(
            step_sig(&p, RULE, true, Some((0, m as u32))),
            first,
            "peek m={m}"
        );
        let st: Vec<_> = p.steps.iter().filter(|s| s.rule == RULE).collect();
        assert!(st.len() == 2 && st.iter().all(|s| s.kernel.entry().as_ref() == ENTRY_128));
        assert_eq!(st[0].launches()[0].args.len(), 10);
        assert_eq!(st[1].launches()[0].args.len(), 8);
        check_defs(
            step_src(st[0]),
            &[("HH_COMMIT", "0"), ("HH_KEEP_WRITE", "0")],
        );
        check_defs(
            step_src(st[1]),
            &[("HH_COMMIT", "1"), ("HH_KEEP_WRITE", "1")],
        );
        if m > 64 {
            for s in &st {
                check_defs(step_src(s), &[("HH_TIER", "3")]);
            }
        }
    }
    for m in [64u64, 65, 80, 128] {
        let p = lo(&[(Rows, m)], Compute::Exact);
        let st = p
            .steps
            .iter()
            .find(|s| s.kernel.entry().as_ref() == ENTRY_128)
            .unwrap();
        check_defs(
            step_src(st),
            &[("HH_TIER", if m <= 64 { "2" } else { "3" })],
        );
    }
}

/// Verifies card plans lower to `intel_delta_hh_decode` and stay readable.
pub fn cases_readable() {
    let b70 = b70_platform();
    let keys = [
        "HH_Q_BF",
        "HH_K_BF",
        "HH_V_BF",
        "HH_O_BF",
        "HH_Q_RMS_BF",
        "HH_Q_SC_BF",
        "HH_K_RMS_BF",
        "HH_K_SC_BF",
    ];
    for bf16 in [true, false] {
        let g = hh_card_graph(bf16, true);
        let io_dt = if bf16 { DType::Bf16 } else { DType::F32 };
        let b = if bf16 { "1" } else { "0" };
        for &rows in &CARD_ROWS {
            let plan = lower_hh(&b70, &g, &[(Rows, rows as u64)], bf16, Compute::Bf16, None);
            let step = plan
                .steps
                .iter()
                .find(|s| s.rule == RULE)
                .expect("hh decode");
            assert_eq!(step.kernel.entry().as_ref(), ENTRY_128);
            assert_eq!(plan.inputs[0].form.dtype(), io_dt);
            assert_eq!(plan.inputs[5].form.dtype(), DType::U32);
            let pairs: Vec<_> = keys.iter().map(|&k| (k, b)).collect();
            check_defs(step_src(step), &pairs);
            assert!(slot_readable(&plan, step.write), "hh unreadable m={rows}");
        }
    }
}

/// Builds a Nano TP4 graph for interpreter or card verification.
pub fn hh_card_graph(io_bf16: bool, qk_norm: bool) -> Graph {
    hh_slots_graph(4, io_bf16, qk_norm)
}

/// The card's graph with `seqs` slots.
pub(super) fn hh_slots_graph(seqs: u64, io_bf16: bool, qk_norm: bool) -> Graph {
    hh_graph([seqs, 6, 3, 128, 64], io_bf16, qk_norm)
}

/// Lowers `g` at `rows` for card execution.
pub fn hh_card_plan(g: &Graph, rows: u64, bf16: bool) -> Plan {
    lower_hh(
        &b70_platform(),
        g,
        &[(Rows, rows)],
        bf16,
        Compute::Bf16,
        None,
    )
}

fn nano_spec(rows: usize, qk_norm: bool) -> DeltaRefSpec {
    let mut s = base_spec(128, 64, 3, 0, qk_norm);
    (s.seqs, s.rows) = (4, rows);
    s
}

/// Generates Nano TP4 decode inputs with dup and reset rows.
#[allow(clippy::type_complexity)]
pub fn hh_card_inputs(
    rows: usize,
    seed: u64,
) -> (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<u32>,
    Vec<u32>,
) {
    // Slot 0 repeats with dup and reset rows.
    const SL: [u32; 16] = [0, 1, 0, 2, 0, 1, 3, 0, 2, 0, 3, 1, 0, 2, 3, 0];
    const PO: [u32; 16] = [1, 0, 1, 0, 0, 1, 0, 1, 1, 2, 1, 2, 3, 2, 2, 4];
    let c = build_case(
        nano_spec(rows, true),
        (0..rows).map(|r| SL[r % 16]).collect(),
        (0..rows).map(|r| PO[r % 16]).collect(),
        seed,
    );
    (c.q, c.k, c.v, c.decay, c.rate, c.slots, c.positions)
}

/// Checks `tessera_interp` outputs against host-C `hh_decode.kernel`.
#[allow(clippy::type_complexity)]
pub fn check_interp(
    ins: (&[f32], &[f32], &[f32], &[f32], &[f32], &[u32], &[u32]),
    want_out: &[f32],
    qk_norm: bool,
    bf16: bool,
    out_bf16: bool,
) {
    let (q, k, v, decay, rate, slots, positions) = ins;
    let mut sp = nano_spec(slots.len(), qk_norm);
    sp.io_flags = match (bf16, out_bf16) {
        (true, true) => 0x27,
        (true, false) => 0x07,
        _ => 0,
    };
    let state_in = vec![0.0f32; 4 * 6 * 128 * 64];
    let rin = DeltaRefIn {
        spec: sp,
        q,
        k,
        v,
        decay,
        rate,
        slots,
        positions,
        state_in: &state_in,
    };
    let k_ok = key_from_spec(sp, 2, false, [bf16 && qk_norm; 4]);
    let k_no = key_from_spec(sp, 2, false, [false; 4]);
    let (mut drv, mut units) = (driver_globals(), Units::new());
    add_text(&mut drv, &mut units, k_ok, "ok");
    add_text(&mut drv, &mut units, k_no, "no");
    emit_case_bufs(&mut drv, "hi", &rin);
    push_f32_arr(&mut drv, "hi_want", want_out);
    let (olen, slen, blocks) = (
        want_out.len(),
        state_in.len(),
        sp.seqs * sp.heads * sp.width.div_ceil(16),
    );
    let _ = writeln!(
        drv,
        "static int bf_ord(ushort b) {{ return (b & 0x7fffu) == 0 ? 0 : ((b & 0x8000u) ? -(int)(b & 0x7fffu) : (int)b); }}\nstatic ushort f2bf_h(float x) {{ uint u; memcpy(&u, &x, 4); uint r = (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u; return (ushort)(((u & 0x7fffffffu) > 0x7f800000u) ? (((u >> 16u) & 0x8000u) | 0x7fc0u) : r); }}\nstatic int eval_one(void (*fn)(void), int neg) {{ uchar *ob = (uchar *)calloc({olen}ULL, {ob}ULL); float *sb = (float *)calloc({slen}ULL, 4ULL); g_q = hi_q; g_k = hi_k; g_v = hi_v; g_d = hi_d; g_r = hi_r; g_sl = hi_sl; g_po = hi_po; g_st = sb; g_out = ob; g_rows = {rows}u; run_grid({blocks}u, 1u, 64, fn); int max_u = 0; float max_d = 0.0f; for (size_t i = 0; i < {olen}ULL; i++) {{ float got = {obf} ? idl_bf2f_h(((ushort *)ob)[i]) : ((float *)ob)[i]; float d = fabsf(got - hi_want[i]); if (d > max_d) max_d = d; int u = abs(bf_ord(f2bf_h(got)) - bf_ord(f2bf_h(hi_want[i]))); if (u > max_u) max_u = u; }} free(ob); free(sb); int bad = {obf} ? (max_u > 1) : (max_d > 1e-5f); if (neg) {{ if (!bad) {{ fprintf(stderr, \"neg passed max_u=%d max_d=%g\\n\", max_u, max_d); return 1; }} return 0; }} if (bad) {{ fprintf(stderr, \"hh interp fail max_u=%d max_d=%g\\n\", max_u, max_d); return 1; }} return 0; }}\nint main(void) {{ if (eval_one(th_ok, 0)) return 1; if ({do_neg} && eval_one(th_no, 1)) return 1; return 0; }}",
        ob = if out_bf16 { 2 } else { 4 },
        obf = u32::from(out_bf16),
        rows = sp.rows,
        do_neg = i32::from(bf16 && qk_norm),
    );
    run_units("hh_interp", &units, &drv);
}

pub(super) struct CaseData {
    spec: DeltaRefSpec,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    decay: Vec<f32>,
    rate: Vec<f32>,
    slots: Vec<u32>,
    positions: Vec<u32>,
    state_in: Vec<f32>,
}

impl CaseData {
    pub(super) fn ref_in(&self) -> DeltaRefIn<'_> {
        DeltaRefIn {
            spec: self.spec,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            decay: &self.decay,
            rate: &self.rate,
            slots: &self.slots,
            positions: &self.positions,
            state_in: &self.state_in,
        }
    }
}

fn fill_range(n: usize, lo: f32, hi: f32, seed: u64) -> Vec<f32> {
    let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
    gen_vec(n, half, seed)
        .into_iter()
        .map(|v| v + mid)
        .collect()
}

pub(super) fn build_case(
    spec: DeltaRefSpec,
    slots: Vec<u32>,
    positions: Vec<u32>,
    seed: u64,
) -> CaseData {
    assert_eq!((slots.len(), positions.len()), (spec.rows, spec.rows));
    let (r, h, kh, dk, dv, hh) = (
        spec.rows,
        spec.heads,
        spec.kv_heads,
        spec.key_width,
        spec.width,
        spec.householder,
    );
    CaseData {
        spec,
        q: fill_range(r * kh * dk, -0.8, 0.8, seed),
        k: fill_range(r * kh * hh * dk, -0.35, 0.35, seed + 17),
        v: fill_range(r * h * hh * dv, -0.7, 0.7, seed + 31),
        decay: fill_range(r * h, -0.45, -0.02, seed + 47),
        rate: fill_range(r * h * hh, 0.08, 0.45, seed + 61),
        state_in: fill_range(spec.seqs * h * dk * dv, -0.5, 0.5, seed + 79),
        slots,
        positions,
    }
}

fn push_c_arr<T>(
    out: &mut String,
    ty: &str,
    name: &str,
    vals: &[T],
    zero: &str,
    item: impl Fn(&mut String, &T),
) {
    let n = vals.len().max(1);
    let _ = writeln!(
        out,
        "static const {ty} {name}[{n}] __attribute__((aligned(16))) = {{"
    );
    if vals.is_empty() {
        out.push_str(zero);
    } else {
        for (i, v) in vals.iter().enumerate() {
            if i > 0 {
                out.push_str(if i % 8 == 0 { ",\n" } else { ", " });
            }
            item(out, v);
        }
    }
    out.push_str("\n};\n");
}

fn push_f32_arr(out: &mut String, name: &str, vals: &[f32]) {
    push_c_arr(out, "float", name, vals, "0.0f", |s, &v| {
        let _ = write!(s, "{v:.9e}f");
    });
}

pub(super) fn emit_case_bufs(drv: &mut String, p: &str, c: &DeltaRefIn<'_>) {
    let is_bf = |b: u8| ((c.spec.io_flags >> b) & 1) != 0;
    for (suf, vals, bit) in [
        ("q", c.q, 0),
        ("k", c.k, 1),
        ("v", c.v, 2),
        ("d", c.decay, 3),
        ("r", c.rate, 4),
    ] {
        let nm = format!("{p}_{suf}");
        if is_bf(bit) {
            push_c_arr(drv, "ushort", &nm, vals, "0u", |s, &v| {
                let _ = write!(s, "0x{:04x}u", f2bf(v));
            });
        } else {
            push_f32_arr(drv, &nm, vals);
        }
    }
    for (suf, vals) in [("sl", c.slots), ("po", c.positions)] {
        push_c_arr(drv, "uint", &format!("{p}_{suf}"), vals, "0u", |s, &v| {
            let _ = write!(s, "{v}u");
        });
    }
    push_f32_arr(drv, &format!("{p}_si"), c.state_in);
}

#[allow(clippy::too_many_arguments)]
fn emit_parity_case(
    drv: &mut String,
    units: &mut Units,
    idx: usize,
    case: &CaseData,
    tier: u8,
    commit: bool,
    qk_bf: [bool; 4],
    tol: [f32; 2],
) {
    let sp = case.spec;
    let is_bf = |b: u8| ((sp.io_flags >> b) & 1) != 0;
    let ref_out = ref_delta_bf(&case.ref_in(), qk_bf);
    let p = format!("c{idx}");
    add_text(drv, units, key_from_spec(sp, tier, commit, qk_bf), &p);
    emit_case_bufs(drv, &p, &case.ref_in());
    push_f32_arr(drv, &format!("{p}_ro"), &ref_out.out);
    push_f32_arr(drv, &format!("{p}_rs"), &ref_out.state);
    let blocks = sp.seqs * sp.heads * sp.width.div_ceil(16);
    let (out_len, st_len) = (ref_out.out.len(), ref_out.state.len());
    let out_bytes = out_len * if is_bf(5) { 2 } else { 4 };
    let _ = writeln!(
        drv,
        "static int run_{p}(void) {{ size_t ob = {out_bytes}ULL, sb = {st_len}ULL * 4ULL; uchar *obuf = (uchar *)calloc(ob + 16ULL, 1); float *kbuf = (float *)malloc(sb + 16ULL); memcpy(kbuf, {p}_si, sb); uint gm = 0x{GUARD_MAGIC:08x}u; for (int g = 0; g < 4; g++) {{ memcpy(obuf + ob + (size_t)g * 4ULL, &gm, 4); memcpy(((uchar *)kbuf) + sb + (size_t)g * 4ULL, &gm, 4); }} g_q = {p}_q; g_k = {p}_k; g_v = {p}_v; g_d = {p}_d; g_r = {p}_r; g_sl = {p}_sl; g_po = {p}_po; g_st = kbuf; g_out = obuf; g_rows = {rows}u; run_grid({blocks}u, 1u, 64, th_{p}); if ({comm}) {{ float *zbuf = (float *)malloc(sb); memcpy(zbuf, {p}_si, sb); g_st = zbuf; g_rows = 0u; run_grid({blocks}u, 1u, 64, th_{p}); int zbad = memcmp(zbuf, {p}_si, sb) != 0; free(zbuf); if (zbad) {{ fprintf(stderr, \"{p}: commit rows=0 wrote state\\n\"); free(obuf); free(kbuf); return 1; }} }} for (int g = 0; g < 4; g++) {{ uint v1 = 0, v2 = 0; memcpy(&v1, obuf + ob + (size_t)g * 4ULL, 4); memcpy(&v2, ((uchar *)kbuf) + sb + (size_t)g * 4ULL, 4); if (v1 != gm || v2 != gm) {{ fprintf(stderr, \"{p}: guard overwritten\\n\"); return 1; }} }} float mo = 0.0f, dot_o = 0.0f, na_o = 0.0f, nb_o = 0.0f; if (!{comm}) {{ for (size_t i = 0; i < {out_len}ULL; i++) {{ float got = {obf} ? idl_bf2f_h(((ushort *)obuf)[i]) : ((float *)obuf)[i]; float expv = {p}_ro[i]; float d = fabsf(got - expv); if (d > mo) mo = d; dot_o += got * expv; na_o += got * got; nb_o += expv * expv; }} }} float cos_o = (na_o > 0.0f && nb_o > 0.0f) ? (dot_o / sqrtf(na_o * nb_o)) : 1.0f; float ms = 0.0f, dot_s = 0.0f, na_s = 0.0f, nb_s = 0.0f; for (size_t i = 0; i < {st_len}ULL; i++) {{ float got = kbuf[i], expv = {p}_rs[i]; float d = fabsf(got - expv); if (d > ms) ms = d; dot_s += got * expv; na_s += got * got; nb_s += expv * expv; }} float cos_s = (na_s > 0.0f && nb_s > 0.0f) ? (dot_s / sqrtf(na_s * nb_s)) : 1.0f; free(obuf); free(kbuf); if (mo > {t0:.9e}f || ms > {t0:.9e}f || cos_o < {t1:.9e}f || cos_s < {t1:.9e}f) {{ fprintf(stderr, \"{p}: mo=%g ms=%g cos_o=%g cos_s=%g\\n\", mo, ms, cos_o, cos_s); return 1; }} return 0; }}",
        rows = sp.rows,
        comm = i32::from(commit),
        obf = u32::from(is_bf(5)),
        t0 = tol[0],
        t1 = tol[1],
    );
}

pub(super) fn driver_globals() -> String {
    format!(
        "{HOST_RT}\nstatic const void *g_q, *g_k, *g_v, *g_d, *g_r;\nstatic const uint *g_sl, *g_po;\nstatic float *g_st;\nstatic void *g_out;\nstatic uint g_rows;\n"
    )
}

pub(super) fn base_spec(dk: usize, dv: usize, hh: usize, io_flags: u8, norm: bool) -> DeltaRefSpec {
    DeltaRefSpec {
        seqs: 3,
        rows: 5,
        heads: 6,
        kv_heads: 3,
        key_width: dk,
        width: dv,
        householder: hh,
        scale: (dk as f32).sqrt().recip(),
        io_flags,
        keep_write: true,
        q_norm: norm,
        k_norm: norm,
        q_eps: 1e-6,
        q_scale: (dk as f32).sqrt().recip(),
        k_eps: 1e-6,
        k_scale: (2.0 / dk as f32).sqrt(),
    }
}

/// Runs host-C parity across all four tiers and negative control.
pub fn hh_parity_gate() {
    let (ft, bt) = ([1e-4, 0.999_999], [2e-2, 0.999]);
    let (mut s0, mut s2, mut s3) = (
        base_spec(128, 64, 3, 0, false),
        base_spec(64, 40, 4, 0, true),
        base_spec(64, 40, 2, 0x3f, false),
    );
    let (mut s4, mut s5, mut s6, mut s7) = (
        base_spec(128, 64, 3, 0x27, true),
        base_spec(128, 64, 3, 0x07, true),
        base_spec(128, 64, 3, 0x27, true),
        base_spec(64, 40, 3, 0x27, true),
    );
    (s0.rows, s2.keep_write, s3.heads, s3.kv_heads) = (6, false, 4, 2);
    (s4.rows, s5.q_scale, s5.k_scale, s6.rows) = (1, 1.0, (128.0f32).sqrt().recip(), 4);
    (s7.rows, s7.heads, s7.kv_heads) = (72, 2, 1);
    let c0 = build_case(s0, vec![0, 2, 0, 0, 2, 0], vec![4, 0, 4, 0, 0, 1], 11);
    let c5 = build_case(s5, vec![0, 1, 0, 2, 1], vec![1, 2, 2, 0, 3], 131);
    let r5_bf = ref_delta_bf(&c5.ref_in(), [true, false, true, true]);
    assert!(max_abs_diff(&r5_bf.out, &ref_delta_hh_rows(&c5.ref_in()).out) > 1e-3);
    let sl7: Vec<u32> = (0..72)
        .map(|i| {
            if (62..=66).contains(&i) {
                0
            } else {
                (i % 3) as u32
            }
        })
        .collect();
    let po7: Vec<u32> = (0..72)
        .map(|i| match i {
            64 => 64,
            65 => 0,
            _ => (i + 1) as u32,
        })
        .collect();
    let (mut drv, mut units, mut n) = (driver_globals(), Vec::new(), 0usize);
    let mut go = |c: &CaseData, tier: u8, comm: bool, bf: [bool; 4], tol: [f32; 2]| {
        emit_parity_case(&mut drv, &mut units, n, c, tier, comm, bf, tol);
        n += 1;
    };
    go(&c0, 2, false, [false; 4], ft);
    let s1 = base_spec(128, 64, 3, 0x27, true);
    go(
        &build_case(s1, vec![1, 0, 1, 2, 0], vec![2, 0, 3, 5, 1], 29),
        2,
        false,
        [true; 4],
        bt,
    );
    go(
        &build_case(s2, vec![0, 1, 0, 2, 1], vec![3, 1, 4, 0, 1], 47),
        2,
        false,
        [false; 4],
        ft,
    );
    let (sl3, po3) = (vec![2, 2, 0, 1, 0], vec![u32::MAX, u32::MAX, 7, 2, 8]);
    go(&build_case(s3, sl3, po3, 71), 2, false, [false; 4], bt);
    go(
        &build_case(s4, vec![1], vec![5], 89),
        0,
        false,
        [true; 4],
        bt,
    );
    go(&c5, 2, false, [true, false, true, true], ft);
    go(
        &build_case(s6, vec![0; 4], vec![2, 2, 0, 1], 157),
        1,
        true,
        [true; 4],
        bt,
    );
    go(&build_case(s7, sl7, po7, 173), 3, false, [true; 4], bt);
    let mut bad = build_case(s0, vec![0, 2, 0, 0, 2, 0], vec![4, 0, 4, 0, 0, 1], 11);
    bad.v[0] += 5.0;
    let good_ref = ref_delta_hh_rows(&c0.ref_in());
    assert!(max_abs_diff(&good_ref.out, &ref_delta_hh_rows(&bad.ref_in()).out) > 1e-3);
    assert!(cosine_f32(&good_ref.out, &good_ref.out) > 0.999_999);
    let blk = s0.seqs * s0.heads * s0.width.div_ceil(16);
    let _ = writeln!(
        drv,
        "static int run_neg(void) {{ size_t vlen = {vlen}ULL, sb = {slen}ULL * 4ULL; float *vb = (float *)malloc(vlen * 4ULL), *obuf = (float *)calloc({olen}ULL, 4ULL), *kbuf = (float *)malloc(sb); memcpy(vb, c0_v, vlen * 4ULL); vb[0] += 5.0f; memcpy(kbuf, c0_si, sb); g_q = c0_q; g_k = c0_k; g_v = vb; g_d = c0_d; g_r = c0_r; g_sl = c0_sl; g_po = c0_po; g_st = kbuf; g_out = obuf; g_rows = {rows}u; run_grid({blk}u, 1u, 64, th_c0); float mo = 0.0f; for (size_t i = 0; i < {olen}ULL; i++) {{ float d = fabsf(obuf[i] - c0_ro[i]); if (d > mo) mo = d; }} free(vb); free(obuf); free(kbuf); if (mo <= 1e-4f) {{ fprintf(stderr, \"neg control did not fail: mo=%g\\n\", mo); return 1; }} return 0; }}",
        vlen = c0.v.len(),
        olen = good_ref.out.len(),
        slen = good_ref.state.len(),
        rows = s0.rows,
    );
    let body: String = (0..n)
        .map(|i| format!("if (run_c{i}()) return 1; "))
        .collect();
    let _ = writeln!(
        drv,
        "int main(void) {{ {body}if (run_neg()) return 1; return 0; }}"
    );
    run_units("hh_parity", &units, &drv);
}

/// Emits bit-exact cross-tier invariance check across 1..=64 rows.
fn emit_row_inv(
    drv: &mut String,
    units: &mut Units,
    id: usize,
    (dk, dv, io_flags, norm, seed): (usize, usize, u8, bool, u64),
) {
    let (max_m, seqs, heads, kv_heads, hh) = (64usize, 4usize, 4usize, 2usize, 3usize);
    let is_bf = |b: u8| ((io_flags >> b) & 1) != 0;
    let mut spec = base_spec(dk, dv, hh, io_flags, norm);
    (spec.seqs, spec.rows, spec.heads, spec.kv_heads) = (seqs, max_m, heads, kv_heads);
    let slots: Vec<u32> = (0..max_m)
        .map(|r| if r == 0 { 0 } else { 1 + ((r as u32 - 1) % 3) })
        .collect();
    let positions: Vec<u32> = (0..max_m)
        .map(|r| if r == 0 { 5 } else { 1 + (r as u32) })
        .collect();
    let c = build_case(spec, slots, positions, seed);
    let p = format!("iv{id}");
    emit_case_bufs(drv, &p, &c.ref_in());
    let qk_bf = [norm && is_bf(0); 4];
    for tier in 0u8..=2u8 {
        let key = key_from_spec(spec, tier, false, qk_bf);
        add_text(drv, units, key, &format!("{p}_t{tier}"));
    }
    let blocks = seqs * heads * dv.div_ceil(16);
    let (rob, ssb) = (
        heads * dv * if is_bf(5) { 2 } else { 4 },
        heads * dk * dv * 4,
    );
    let (asb, vbytes) = (seqs * ssb, c.v.len() * if is_bf(2) { 2 } else { 4 });
    let _ = writeln!(
        drv,
        "static int run_{p}(void) {{ const uint ms[10] = {{1u, 2u, 3u, 4u, 5u, 8u, 16u, 32u, 48u, 64u}}; uchar *ref_o = (uchar *)calloc({rob}ULL, 1), *ref_s = (uchar *)calloc({ssb}ULL, 1); uchar *obuf = (uchar *)calloc(64ULL * {rob}ULL, 1); float *kbuf = (float *)malloc({asb}ULL); for (int k = 0; k < 10; k++) {{ memset(obuf, 0, 64ULL * {rob}ULL); memcpy(kbuf, {p}_si, {asb}ULL); g_q = {p}_q; g_k = {p}_k; g_v = {p}_v; g_d = {p}_d; g_r = {p}_r; g_sl = {p}_sl; g_po = {p}_po; g_st = kbuf; g_out = obuf; g_rows = ms[k]; void (*fn)(void) = (ms[k] == 1u) ? th_{p}_t0 : ((ms[k] <= 4u) ? th_{p}_t1 : th_{p}_t2); run_grid({blocks}u, 1u, 64, fn); if (k == 0) {{ memcpy(ref_o, obuf, {rob}ULL); memcpy(ref_s, kbuf, {ssb}ULL); }} else if (memcmp(ref_o, obuf, {rob}ULL) != 0 || memcmp(ref_s, kbuf, {ssb}ULL) != 0) {{ fprintf(stderr, \"{p}: drift at m=%u\\n\", ms[k]); free(ref_o); free(ref_s); free(obuf); free(kbuf); return 1; }} }} uchar *vbad = (uchar *)malloc({vbytes}ULL); memcpy(vbad, {p}_v, {vbytes}ULL); vbad[1] ^= 0x40u; memset(obuf, 0, 64ULL * {rob}ULL); memcpy(kbuf, {p}_si, {asb}ULL); g_v = vbad; g_rows = 4u; run_grid({blocks}u, 1u, 64, th_{p}_t1); int eq = (memcmp(ref_o, obuf, {rob}ULL) == 0 && memcmp(ref_s, kbuf, {ssb}ULL) == 0); free(vbad); free(ref_o); free(ref_s); free(obuf); free(kbuf); return eq ? 1 : 0; }}"
    );
}

/// Verifies bit-exact output and state across tiers and batch sizes.
pub fn hh_row_inv() {
    let cfgs = [
        (128usize, 64usize, 0u8, false, 101u64),
        (128, 64, 0x27, true, 211),
        (64, 40, 0, true, 307),
        (64, 40, 0x27, false, 409),
    ];
    let mut drv = driver_globals();
    let mut units = Vec::new();
    for (i, &cfg) in cfgs.iter().enumerate() {
        emit_row_inv(&mut drv, &mut units, i, cfg);
    }
    let body: String = (0..cfgs.len())
        .map(|i| format!("if (run_iv{i}()) return 1; "))
        .collect();
    let _ = writeln!(drv, "int main(void) {{ {body}return 0; }}");
    run_units("hh_row_inv", &units, &drv);
}
