//! Reference, plan and compile gates for FP8 listed attention.

use std::process::Command;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{Bf16, DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Arg, Backend, Device, Pins, Plan, Platform, Shape, Source, kept, lower};
use tessera_testkit::Scratch;
use tessera_trace::Model;

use super::listed_fp8_harness::{Build, Case, Host, Inputs};
use crate::{LISTED_KILL, LISTED_WIDTH, THREADS, group_slm};

const SCALE: f32 = 0.0625;

/// Bounds of one graph with listed or whole attention.
#[derive(Clone, Copy, Debug)]
pub(super) struct Site {
    pub seqs: usize,
    pub rows: usize,
    pub context: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub picks: Option<usize>,
    /// The list ranks causal scores, not an input.
    pub ranked: bool,
    pub scale: f32,
}

/// Ragged attention over kept rows, or over plain keys.
pub(super) fn graph(s: &Site, kept_rows: bool, dtype: DType) -> Graph {
    let mut dims = vec![
        Dim::bounded(Context, s.context as u64),
        Dim::bounded(Rows, s.rows as u64),
        Dim::fixed(Seqs, s.seqs as u64),
        Dim::fixed(Heads, s.heads as u64),
        Dim::fixed(KvHeads, s.kv_heads as u64),
        Dim::fixed(HeadDim, LISTED_WIDTH as u64),
    ];
    dims.extend(s.picks.map(|p| Dim::fixed(Picks, p as u64)));
    let m = Model::new(dims);
    let port = |role, ty| Port { role, ty };
    let kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], dtype);
    let row = if kept_rows {
        TensorType::new([Rows, KvHeads, HeadDim], dtype)
    } else {
        kv.clone()
    };
    let mut ports = vec![
        port(Role::Tokens, TensorType::new([Rows, Heads, HeadDim], dtype)),
        port(Role::Tokens, row.clone()),
        port(Role::Tokens, row),
        port(Role::Slots, TensorType::new([Rows], DType::U32)),
        port(Role::Positions, TensorType::new([Rows], DType::U32)),
    ];
    if s.ranked {
        ports.push(port(
            Role::Tokens,
            TensorType::new([Rows, Context], DType::F32),
        ));
    } else if s.picks.is_some() {
        ports.push(port(
            Role::Picks,
            TensorType::new([Rows, Picks], DType::U32),
        ));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[3], &ins[4]];
    let ids = match ins.get(5) {
        Some(scores) if s.ranked => Some(scores.causal(by[1]).top_k(Picks)),
        given => given.cloned(),
    };
    let (mut k, mut v) = (ins[1].clone(), ins[2].clone());
    if kept_rows {
        k = k.append(&m.kept(kv.clone()), by);
        v = v.append(&m.kept(kv), by);
    }
    let out = m.attend_rows(Mask::Causal, s.scale, [&ins[0], &k, &v], by, ids.as_ref());
    m.finish([(Role::Logits, &out)])
}

/// The reference interpreter's output for `i`.
pub fn reference(i: &Inputs) -> Vec<f32> {
    use tessera_interp::Tensor;
    let site = Site {
        seqs: i.seqs,
        rows: i.rows,
        context: i.keys,
        heads: i.heads,
        kv_heads: i.kv_heads,
        picks: i.from_list.then_some(i.picks),
        ranked: false,
        scale: i.scale,
    };
    let g = graph(&site, false, DType::F32);
    let kv = vec![site.seqs, i.keys, i.kv_heads, LISTED_WIDTH];
    let mut ins = vec![
        Tensor::f32(vec![i.rows, i.heads, LISTED_WIDTH], i.q.clone()),
        Tensor::f32(kv.clone(), i.stored(&i.k)),
        Tensor::f32(kv, i.stored(&i.v)),
        Tensor::u32(vec![i.rows], i.slots.clone()),
        Tensor::u32(vec![i.rows], i.positions.clone()),
    ];
    if i.from_list {
        ins.push(Tensor::u32(vec![i.rows, i.picks], i.ids.clone()));
    }
    let out = tessera_interp::run(&g, &[], 0, &ins).unwrap();
    out[0].floats().unwrap().to_vec()
}

/// A device keeping `kept_form` rows and computing in `wide`.
pub(super) fn device(
    backend: &str,
    arch: &str,
    kv: &str,
    wide: DType,
    paged: bool,
    knob: &str,
) -> Device {
    let mut plat = Platform::preset("intel", "0xe223").expect("0xe223 preset");
    plat.backend = backend.into();
    plat.arch = arch.into();
    let wide = if wide == DType::F32 {
        F32_FORM
    } else {
        BF16_FORM
    };
    let pins = Pins {
        kept: if kv == "fp8" { FP8_FORM } else { BF16_FORM },
        outputs: wide,
        ..Pins::all(wide)
    };
    let mut dev = Device::default().on(plat).pinned(pins);
    dev.kept = if paged {
        kept::named("paged").expect("paged layout")
    } else {
        kept::DENSE
    };
    for one in knob.split_whitespace() {
        dev.knobs.parse(one).unwrap();
    }
    dev
}

/// Name, entry, launch shape and group bytes per step.
pub(super) fn steps(plan: &Plan) -> Vec<(String, String, Shape, usize)> {
    let of = |s: &tessera_lower::Step| {
        (
            s.kernel.name().to_string(),
            s.kernel.entry().to_string(),
            s.launches()[0].shape,
            s.kernel.needs().group_bytes,
        )
    };
    plan.steps.iter().map(of).collect()
}

/// One shared key head, up to 2,048 listed keys.
pub(super) fn site(heads: usize, context: usize) -> Site {
    Site {
        seqs: 16,
        rows: 2048,
        context,
        heads,
        kv_heads: 1,
        picks: (context > 2048).then_some(2048),
        ranked: false,
        scale: SCALE,
    }
}

fn plan_of(site: &Site, rows: usize, wide: DType, dev: &Device) -> Plan {
    let sizes = [
        (Seqs, 16),
        (Rows, rows as u64),
        (Context, site.context as u64),
    ];
    lower(&graph(site, true, wide), 0, &sizes, dev).unwrap()
}

pub(super) fn plan(rows: usize, heads: usize, context: usize, wide: DType, dev: &Device) -> Plan {
    plan_of(&site(heads, context), rows, wide, dev)
}

pub(super) fn has(plan: &Plan, name: &str) -> bool {
    plan.steps.iter().any(|s| s.kernel.name() == name)
}

pub(super) const B70: [&str; 2] = ["intel", "0xe223"];
/// Prompts in the form that shares keys by four heads.
pub(super) const NO_TILES: &str = "intel_listed_fp8:tiles=0,chip=0xe223";

/// Every launch size takes its form on 0xe223.
fn picks_by_rows() {
    let on = device(B70[0], B70[1], "fp8", DType::Bf16, true, "");
    for (rows, heads, context) in [
        (1, 4, 2048),
        (4, 4, 2048),
        (16, 4, 65_536),
        (31, 4, 262_144),
        (16, 16, 65_536),
        (64, 16, 65_536),
    ] {
        let p = plan(rows, heads, context, DType::Bf16, &on);
        let units = rows * heads / 4;
        let slm = group_slm(4, 0);
        assert_eq!(slm, 32_768);
        let want = [
            (
                "intel_listed_fp8_split".to_string(),
                "intel_listed_fp8_split_paged_bf16_h4_s16_o".to_string(),
                Shape::grid((units * 16, 1), THREADS),
                slm,
            ),
            (
                "intel_listed_fp8_merge".to_string(),
                "intel_listed_fp8_merge_bf16_h4_s16_o".to_string(),
                Shape::grid((units, 1), 256),
                0,
            ),
        ];
        let got = steps(&p);
        assert!(got.ends_with(&want), "{rows} rows, {context} keys: {got:?}");
    }
    splits_below_prompts(&on);
    let on = device(B70[0], B70[1], "fp8", DType::Bf16, true, NO_TILES);
    for (rows, context) in [(65, 2048), (128, 65_536), (512, 262_144)] {
        let p = plan(rows, 16, context, DType::Bf16, &on);
        let want = [(
            "intel_listed_fp8_fill".to_string(),
            "intel_listed_fp8_fill_paged_bf16_bf16_h4_b16".to_string(),
            Shape::grid((rows * 4, 1), THREADS),
            group_slm(4, 16),
        )];
        let got = steps(&p);
        assert!(got.ends_with(&want), "{rows} rows, {context} keys: {got:?}");
    }
}

/// No row count up to 64 leaves the split form.
fn splits_below_prompts(on: &Device) {
    for (heads, context) in [(4, 2048), (4, 65_536), (16, 2048), (16, 262_144)] {
        for rows in 1..=64 {
            let p = plan(rows, heads, context, DType::Bf16, on);
            let split = has(&p, "intel_listed_fp8_split") && has(&p, "intel_listed_fp8_merge");
            assert!(split, "{rows} rows, {heads} heads, {context} keys");
        }
    }
}

/// Forms, layouts and head counts name their own entries.
fn picks_by_form() {
    let dense = device(B70[0], B70[1], "fp8", DType::F32, false, "");
    let got = steps(&plan(4, 2, 65_536, DType::F32, &dense));
    let entry = |i: usize| got[got.len() - 2 + i].1.as_str();
    assert_eq!(entry(0), "intel_listed_fp8_split_dense_f32_h2_s16_o");
    assert_eq!(entry(1), "intel_listed_fp8_merge_f32_h2_s16_o");
    // Bf16 rows keep today's rule and entries.
    let bf16 = device(B70[0], B70[1], "bf16", DType::Bf16, true, "");
    let got = steps(&plan(4, 4, 65_536, DType::Bf16, &bf16));
    let entry = |i: usize| got[got.len() - 2 + i].1.as_str();
    assert_eq!(entry(0), "intel_listed_split_paged_256");
    assert_eq!(entry(1), "intel_listed_merge_bf16");
}

/// A list counts as ranked if it is a causal top list.
fn marks_ranked() {
    let dev = device(B70[0], B70[1], "fp8", DType::Bf16, true, "");
    for (ranked, mark) in [(false, 1), (true, 2)] {
        let site = Site {
            ranked,
            ..site(4, 65_536)
        };
        let p = plan_of(&site, 4, DType::Bf16, &dev);
        let split = p
            .steps
            .iter()
            .find(|s| s.kernel.name() == "intel_listed_fp8_split")
            .unwrap();
        assert_eq!(split.launches()[0].args[18], Arg::count(mark));
    }
}

/// The knob and the kill switch restore the shared kernel.
#[allow(clippy::disallowed_methods)]
fn switches_off() {
    let dev = |knob| device(B70[0], B70[1], "fp8", DType::Bf16, true, knob);
    let at = |dev: &Device| plan(4, 4, 65_536, DType::Bf16, dev);
    let off = steps(&at(&dev("intel_listed_fp8:on=0,chip=0xe223")));
    assert!(
        !off.iter().any(|s| s.0.starts_with("intel_listed")),
        "{off:?}"
    );
    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::set_var(LISTED_KILL, "1") };
    let killed = steps(&at(&dev("")));
    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::remove_var(LISTED_KILL) };
    assert_eq!(killed, off);

    let rows = |n, knob| plan(n, 16, 65_536, DType::Bf16, &dev(knob));
    assert!(has(
        &rows(128, "intel_listed_fp8:fill_rows=512"),
        "intel_listed_fp8_split"
    ));
    let short = "intel_listed_fp8:order=0 intel_listed_fp8:splits=8";
    assert!(has(&rows(1, short), "listed_attend"));
    for (backend, arch) in [
        ("intel", "0xe20b"),
        ("cuda", "sm_120"),
        ("rocm", "gfx1151"),
        ("metal", "apple9"),
    ] {
        let other = device(backend, arch, "fp8", DType::Bf16, true, "");
        let got = steps(&at(&other));
        assert!(
            !got.iter().any(|s| s.0.starts_with("intel_listed_fp8")),
            "{backend}/{arch}"
        );
    }
}

/// Ordered splits lower at 16, 8, 4 and 1.
fn picks_ordered(splits: usize) {
    let rounds = 2048usize.div_ceil(splits * THREADS);
    let tag = if rounds == 1 {
        "_o".to_string()
    } else {
        format!("_o{rounds}")
    };
    let knob = format!("intel_listed_fp8:order=1 intel_listed_fp8:splits={splits}");
    let dev = device(B70[0], B70[1], "fp8", DType::Bf16, true, &knob);
    let got = steps(&plan(32, 4, 65_536, DType::Bf16, &dev));
    let want = [
        (
            "intel_listed_fp8_split".to_string(),
            format!("intel_listed_fp8_split_paged_bf16_h4_s{splits}{tag}"),
            Shape::grid((32 * splits, 1), THREADS),
            group_slm(4, 0),
        ),
        (
            "intel_listed_fp8_merge".to_string(),
            format!("intel_listed_fp8_merge_bf16_h4_s{splits}_o"),
            Shape::grid((32, 1), 256),
            0,
        ),
    ];
    assert!(got.ends_with(&want), "splits={splits}: {got:?}");
    if splits == 8 {
        for (backend, arch) in [
            ("intel", "0xe20b"),
            ("cuda", "sm_120"),
            ("rocm", "gfx1151"),
            ("metal", "apple9"),
        ] {
            let other = device(backend, arch, "fp8", DType::Bf16, true, &knob);
            let got = steps(&plan(32, 4, 65_536, DType::Bf16, &other));
            assert!(
                !got.iter().any(|s| s.0.starts_with("intel_listed_fp8")),
                "{backend}/{arch}"
            );
        }
    }
}

/// Checks selection, entries, thresholds and off switches.
pub fn fp8_plan_gate() {
    picks_by_rows();
    picks_by_form();
    marks_ranked();
    switches_off();
    for splits in [16, 8, 4, 1] {
        picks_ordered(splits);
    }
}

/// The fields of `entry` in a device binary's `.ze_info`.
fn facts(bin: &std::path::Path, entry: &str, keys: &[&str]) -> Vec<u32> {
    let run = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(bin)
        .output()
        .unwrap();
    let info = String::from_utf8_lossy(&run.stdout).replace("\\n", "\n");
    let own: Vec<&str> = info
        .lines()
        .map(str::trim)
        .skip_while(|l| !named(l, entry))
        .collect();
    let of = |key: &&str| {
        let at = own
            .iter()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'));
        at.map_or(0, |v| v.trim().parse().unwrap())
    };
    keys.iter().map(of).collect()
}

fn named(line: &str, entry: &str) -> bool {
    line.strip_prefix("- name:")
        .is_some_and(|n| n.trim() == entry)
}

/// Compiles one shipped text for 0xe223 at 128 registers.
pub(super) fn compile(text: &str, entry: &str, slm: usize) {
    let dir = Scratch::new(&format!("ocloc-{entry}"));
    let (cl, out) = (dir.join("k.cl"), dir.join("out"));
    std::fs::write(&cl, text).unwrap();
    let run = Command::new("ocloc")
        .args(["compile", "-device", "0xe223", "-options", "-cl-std=CL2.0"])
        .arg("-file")
        .arg(&cl)
        .arg("-out_dir")
        .arg(&out)
        .output()
        .unwrap();
    let log = [run.stdout, run.stderr].concat();
    let log = String::from_utf8_lossy(&log);
    let bad = log.contains("warning:") || log.contains("error:");
    assert!(run.status.success() && !bad, "{entry}: {log}");
    let bin = std::fs::read_dir(&out)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "bin"))
        .unwrap();
    let keys = [
        "grf_count",
        "simd_size",
        "slm_size",
        "spill_size",
        "private_size",
        "scratch_size",
    ];
    let got = facts(&bin, entry, &keys);
    assert_eq!(got, [128, 16, slm as u32, 0, 0, 0], "{entry}: {keys:?}");
}

/// Compiles every entry the plans of 0xe223 ship.
pub fn fp8_compile_gate() {
    if Command::new("ocloc").arg("--version").output().is_err() {
        return;
    }
    let mut seen = std::collections::BTreeSet::new();
    for wide in [DType::Bf16, DType::F32] {
        for paged in [true, false] {
            let dev = device(B70[0], B70[1], "fp8", wide, paged, "");
            for (rows, heads) in [(4, 1), (4, 2), (4, 4), (128, 1), (128, 2), (128, 4)] {
                for step in &plan(rows, heads, 65_536, wide, &dev).steps {
                    let entry = step.kernel.entry().to_string();
                    let Source::Fixed { text, .. } = step.kernel.source() else {
                        continue;
                    };
                    if entry.starts_with("intel_listed_fp8") && seen.insert(entry.clone()) {
                        let slm = step.kernel.needs().group_bytes;
                        compile(text[Backend::Intel], &entry, slm);
                    }
                }
            }
        }
    }
    // F32 prompts never share a key read by four heads.
    assert_eq!(seen.len(), 28, "{seen:?}");
}

/// Compiles ordered split and merge entries on 0xe223.
pub fn fp8_ordered_compile() {
    if Command::new("ocloc").arg("--version").output().is_err() {
        return;
    }
    let mut seen = std::collections::BTreeSet::new();
    let cases = [
        (16, DType::Bf16, true, &[1, 2, 4][..]),
        (16, DType::Bf16, false, &[1, 2, 4][..]),
        (16, DType::F32, true, &[1, 2, 4][..]),
        (16, DType::F32, false, &[1, 2, 4][..]),
        (8, DType::Bf16, true, &[1, 2, 4][..]),
        (8, DType::Bf16, false, &[4][..]),
        (8, DType::F32, true, &[2][..]),
        (4, DType::Bf16, true, &[4][..]),
        (4, DType::Bf16, false, &[4][..]),
        (4, DType::F32, true, &[2][..]),
    ];
    for (splits, wide, paged, heads_list) in cases {
        let knob = format!("intel_listed_fp8:order=1 intel_listed_fp8:splits={splits}");
        let dev = device(B70[0], B70[1], "fp8", wide, paged, &knob);
        for &heads in heads_list {
            for step in &plan(32, heads, 65_536, wide, &dev).steps {
                let entry = step.kernel.entry().to_string();
                let Source::Fixed { text, .. } = step.kernel.source() else {
                    continue;
                };
                if entry.starts_with("intel_listed_fp8") && seen.insert(entry.clone()) {
                    let slm = step.kernel.needs().group_bytes;
                    compile(text[Backend::Intel], &entry, slm);
                }
            }
        }
    }
    assert_eq!(seen.len(), 32, "{seen:?}");
}

/// Ordered build for `splits` splits, 2,048 picks.
pub(super) fn ord_build(splits: usize, out_bf16: bool) -> Build {
    Build {
        share: 4,
        splits,
        blocks: 0,
        near: 0,
        paged: true,
        q_bf16: true,
        out_bf16,
        order: true,
        rounds: 2048usize.div_ceil(splits * THREADS),
    }
}

/// Decode inputs with `keys` visible keys across `rows` rows.
pub(super) fn ord_inputs(rows: usize, keys: u32, picks: Option<usize>, seed: u64) -> Inputs {
    let seqs = rows.min(4) as u32;
    let ctx = if picks.is_some() || keys > 256 {
        2048
    } else {
        256
    };
    Case {
        slots: (0..rows as u32).map(|i| i % seqs).collect(),
        positions: vec![keys - 1; rows],
        keys: ctx,
        heads: 4,
        kv_heads: 1,
        picks,
        page: 64,
        extreme: false,
        q_bf16: true,
        seed,
    }
    .inputs()
}

/// Checks `bytes` against the CPU reference.
pub(super) fn check_ref(bytes: &[u8], i: &Inputs, tag: &str) {
    let got: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let want = reference(i);
    assert_eq!(got.len(), want.len(), "{tag} len");
    let most = i.stored(&i.v).iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f32, |m, x| if x.is_nan() { f32::NAN } else { m.max(x) });
    let far = worst / most;
    assert!(far < 2e-5, "{tag}: gap {far:e}");
}

/// Ordered kernel text with every early exit disabled.
fn disable_skips(text: &str) -> String {
    let top = "if (first >= picks || r.from >= r.to || (!r.listed && first >= r.to - r.from))";
    let mid = "if (!live)";
    let merge = "uint live = sub_group_reduce_add((used && lf_live(mass)) ? (1u << lane) : 0u);";
    assert_eq!(text.matches(top).count(), 1, "top skip");
    assert_eq!(text.matches(mid).count(), 1, "mid skip");
    assert_eq!(text.matches(merge).count(), 1, "merge skip");
    text.replace(top, "if (false)")
        .replace(mid, "if (false)")
        .replace(merge, "uint live = (1u << LF_SPLITS) - 1u;")
}

/// Checks Bf16 output equals rounded f32 output.
fn check_bf16(wide: &Host, splits: usize, kernel: &str, i: &Inputs) {
    let narrow = Host::new(ord_build(splits, true), kernel, &format!("ord{splits}-bf")).unwrap();
    let want: Vec<u8> = wide
        .run(i)
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|b| Bf16::from(f32::from_le_bytes(*b)).0.to_le_bytes())
        .collect();
    assert_eq!(narrow.run(i), want, "s{splits} bf16 round");
}

/// Checks unseen, extreme FP8, NaN and Inf edges.
pub(super) fn check_edges(host: &Host, full: &Host, tag: &str) {
    let mut ext = Case {
        slots: vec![0, 1, 0, 1],
        positions: vec![159, 159, 160, 160],
        keys: 2048,
        heads: 4,
        kv_heads: 1,
        picks: Some(2048),
        page: 64,
        extreme: true,
        q_bf16: true,
        seed: 71,
    }
    .inputs();
    let got = host.run(&ext);
    assert_eq!(got, full.run(&ext), "{tag} extreme");
    check_ref(&got, &ext, &format!("{tag} extreme"));
    // Unseen listed row gives zero and matches full.
    let mut unseen = ord_inputs(4, 160, Some(2048), 72);
    unseen.ids[2048..4096].fill(1000);
    let got = host.run(&unseen);
    assert_eq!(got, full.run(&unseen), "{tag} unseen");
    let as_f32 = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let vals = as_f32(&got);
    let row = vals.len() / 4;
    assert!(vals[row..2 * row].iter().all(|x| *x == 0.0), "{tag} zero");
    // Empty window (from >= to) gives exact zero.
    let mut empty = ord_inputs(4, 16, None, 73);
    empty.keys = 16;
    empty.positions[1] = 100;
    empty.window = [0, 0];
    let got = host.run(&empty);
    assert_eq!(got, full.run(&empty), "{tag} empty window");
    let vals = as_f32(&got);
    assert!(vals[row..2 * row].iter().all(|x| *x == 0.0), "{tag} empty");
    // NaN, +Inf and weightless -Inf propagate NaN.
    ext = ord_inputs(3, 6, None, 74);
    ext.k[0].fill(0x38);
    ext.k[1].fill(0x38);
    ext.q[0] = f32::NAN;
    ext.q[4 * LISTED_WIDTH] = f32::INFINITY;
    ext.q[2 * 4 * LISTED_WIDTH..].fill(f32::NEG_INFINITY);
    let (got, want) = (as_f32(&host.run(&ext)), as_f32(&full.run(&ext)));
    assert!(got[..LISTED_WIDTH].iter().all(|x| x.is_nan()), "{tag} nan");
    assert!(
        got[4 * LISTED_WIDTH..5 * LISTED_WIDTH]
            .iter()
            .all(|x| x.is_nan()),
        "{tag} +inf"
    );
    assert!(
        got[8 * LISTED_WIDTH..].iter().all(|x| x.is_nan()),
        "{tag} -inf"
    );
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(g.is_nan(), w.is_nan(), "{tag} nan mismatch");
        if !g.is_nan() {
            assert_eq!(g.to_bits(), w.to_bits(), "{tag} finite mismatch");
        }
    }
}

/// Mixed-position 17-row batch hitting all split boundaries.
pub(super) fn mixed_inputs(listed: Option<usize>, seed: u64) -> Inputs {
    let pos = vec![
        0, 14, 15, 16, 127, 128, 159, 160, 255, 256, 511, 512, 1023, 1024, 1500, 2046, 2047,
    ];
    Case {
        slots: (0..pos.len() as u32).map(|i| i % 4).collect(),
        positions: pos,
        keys: 2048,
        heads: 4,
        kv_heads: 1,
        picks: listed,
        page: 64,
        extreme: false,
        q_bf16: true,
        seed,
    }
    .inputs()
}

/// Ordered 16-split parity across odd and even sizes.
pub fn fp8_ordered_keys(kernel: &str) {
    let b = ord_build(16, false);
    let Some(host) = Host::new(b, kernel, "ord16") else {
        return;
    };
    let full = Host::new(b, &disable_skips(kernel), "ord16-full").unwrap();
    for rows in [1usize, 15, 16, 17, 32, 64] {
        for keys in [1u32, 15, 16, 128, 160] {
            let i = ord_inputs(rows, keys, None, u64::from(keys) * 64 + rows as u64);
            let got = host.run(&i);
            assert_eq!(got, full.run(&i), "{rows}r {keys}k win");
            if rows <= 17 {
                check_ref(&got, &i, &format!("{rows}r {keys}k win"));
            }
        }
        let listed = matches!(rows, 15 | 16 | 32).then_some(2048);
        let i = ord_inputs(rows, 2048, listed, 900 + rows as u64);
        let got = host.run(&i);
        assert_eq!(got, full.run(&i), "{rows}r 2048k");
        if rows <= 17 {
            check_ref(&got, &i, &format!("{rows}r 2048k"));
        }
    }
    for (k, listed) in [None, Some(2048)].into_iter().enumerate() {
        let i = mixed_inputs(listed, 950 + k as u64);
        let got = host.run(&i);
        assert_eq!(got, full.run(&i), "mixed {listed:?}");
        check_ref(&got, &i, &format!("mixed {listed:?}"));
    }
    check_bf16(&host, 16, kernel, &ord_inputs(17, 160, None, 81));
    check_edges(&host, &full, "s16");
}

/// Eight and four ordered splits match reference.
pub fn fp8_ordered_splits(kernel: &str, splits_list: &[usize]) {
    let full_src = disable_skips(kernel);
    for &splits in splits_list {
        let b = ord_build(splits, false);
        let Some(host) = Host::new(b, kernel, &format!("ord{splits}")) else {
            return;
        };
        let full = Host::new(b, &full_src, &format!("ord{splits}-full")).unwrap();
        for rows in [1usize, 15, 16, 17, 32, 64] {
            for keys in [1u32, 15, 16, 128, 160] {
                let seed = (splits as u64) * 1000 + u64::from(keys) * 16 + rows as u64;
                let i = ord_inputs(rows, keys, None, seed);
                let got = host.run(&i);
                assert_eq!(got, full.run(&i), "s{splits} {rows}r {keys}k");
                if rows <= 17 {
                    check_ref(&got, &i, &format!("s{splits} {rows}r {keys}k"));
                }
            }
        }
        for (k, listed) in [None, Some(2048)].into_iter().enumerate() {
            let i = mixed_inputs(listed, 1100 + (splits as u64) * 10 + k as u64);
            let got = host.run(&i);
            assert_eq!(got, full.run(&i), "s{splits} mixed {listed:?}");
            check_ref(&got, &i, &format!("s{splits} mixed {listed:?}"));
        }
        check_bf16(&host, splits, kernel, &ord_inputs(16, 160, None, 82));
        check_edges(&host, &full, &format!("s{splits}"));
    }
}

/// Ordered splits keep row bits across batches.
pub fn fp8_ordered_rows(kernel: &str, splits_list: &[usize]) {
    let slices: [&[usize]; 7] = [
        &[0],
        &[37],
        &[5, 6],
        &[8, 9, 10, 11],
        &[63, 1, 2, 3, 4],
        &[40, 41, 42, 43, 44, 45, 46, 47],
        &[0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 49, 50, 51],
    ];
    let check = |host: &Host, i: &Inputs| -> Vec<usize> {
        let all = host.run(i);
        let run = all.len() / i.rows;
        slices
            .iter()
            .map(|rows| {
                let got = host.run(&i.rows(rows));
                rows.iter()
                    .enumerate()
                    .filter(|&(at, &r)| got[at * run..][..run] != all[r * run..][..run])
                    .count()
            })
            .collect()
    };
    for &splits in splits_list {
        let b = ord_build(splits, false);
        let Some(host) = Host::new(b, kernel, &format!("ord-rows-{splits}")) else {
            return;
        };
        for (keys, listed) in [(160u32, None), (1501, Some(2048))] {
            let i = ord_inputs(64, keys, listed, u64::from(keys));
            assert_eq!(check(&host, &i), [0; 7], "s{splits} {keys}");
        }
    }
    // Control: row-dependent key mapping must be caught.
    let line = "uint p = first + get_sub_group_id() * LF_LANES + get_sub_group_local_id();";
    let swapped = kernel.replace(
        line,
        "uint p = first + (get_sub_group_id() ^ (units & 1u)) * LF_LANES + get_sub_group_local_id();",
    );
    assert_ne!(swapped, kernel);
    let bad = Host::new(ord_build(16, false), &swapped, "ord-rows-bad").unwrap();
    let whole = ord_inputs(64, 401, None, 22);
    let seen = check(&bad, &whole);
    assert!(seen[0] > 0 && seen[4] > 0 && seen[2] == 0, "{seen:?}");
}
