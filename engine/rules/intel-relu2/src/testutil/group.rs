//! CPU host parity, contract, and `ocloc` gates for `intel_mxfp4_group`.

pub mod pieces;

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Numerics, Op,
    Order, Output, PathSeg, Placement, Port, Region, Role, Row, Select, Shape as GShape, Stage,
    TensorType, View, Weight,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{
    Arg, Backend, Compute, Device, Pick, Plan, Settings, Shape, Slot, Source, Step, T, lower,
};

use crate::group::{
    GROUP_ENTRY, GROUP_KERNEL, GROUP_SLM, GROUP_THREADS, group_draft, group_groups, max_tiles,
    meta_len,
};
use crate::testutil::base::{
    CL_SHIM, HOST_RT, b70_platform, check_ze_limits, f2bf, run_host_cl, with_knobs, ze_fields,
};

/// OpenCL shim additions for subgroup operations on words.
pub(crate) const GROUP_SHIM: &str = r#"
#ifndef CLK_LOCAL_MEM_FENCE
#define CLK_LOCAL_MEM_FENCE 1u
#endif
extern uint host_sg_op(uint v, uint op, uint l);
#define sub_group_reduce_add(v) host_sg_op((v), 0u, 0u)
static inline uint sub_group_reduce_max(uint v) { return host_sg_op(v, 1u, 0u); }
static inline uint sub_group_scan_exclusive_add(uint v) { return host_sg_op(v, 2u, 0u); }
static inline uint sub_group_broadcast(uint v, uint l) { return host_sg_op(v, 3u, l); }
static inline uint ctz(uint v) { return v == 0u ? 32u : (uint)__builtin_ctz(v); }
static inline void vstore3(uint3 v, size_t o, uint *p) {
    p[o * 3] = v.x;
    p[o * 3 + 1] = v.y;
    p[o * 3 + 2] = v.z;
}
"#;

/// Host runtime addition with double-buffered subgroup operations.
const GROUP_RT: &str = r#"
static uint g_op[MAX_T / 16][2][16];
static int g_op_tog[MAX_T];
uint host_sg_op(uint v, uint op, uint at) {
    uint s = g_tid >> 4u, l = g_tid & 15u, r = 0u;
    int bk = g_op_tog[g_tid];
    g_op_tog[g_tid] = bk ^ 1;
    const uint *a = g_op[s][bk];
    g_op[s][bk][l] = v;
    g_state[g_tid] = 1;
    host_yield();
    if (op == 3u) return a[at & 15u];
    for (uint i = 0u; i < (op == 2u ? l : 16u); i++) r = op == 1u ? (r > a[i] ? r : a[i]) : r + a[i];
    return r;
}
extern void intel_mxfp4_group(
    const uint *ids, uint *meta, uint rows, uint count, uint first, uint bm, uint max_tiles);
"#;

/// Host runtime for drivers that run the grouping kernel.
pub(crate) fn group_rt() -> String {
    format!("#define MAX_T {GROUP_THREADS}\n{HOST_RT}{GROUP_RT}")
}

/// Sentinel filling guard words and untouched metadata slots.
const GUARD_WORD: u32 = 0xdead_beef;

/// One grouping test case sent to the host OpenCL runner.
struct GroupCase {
    name: String,
    ids: Vec<u32>,
    count: usize,
    first: usize,
    bm: usize,
}

/// Exact Rust reference output for one grouping pass.
#[derive(Debug, PartialEq, Eq)]
struct RefGroup {
    tile_count: u32,
    tiles: Vec<[u32; 3]>,
    order: Vec<u32>,
    max_t: usize,
    words: usize,
}

/// Maps one expert id to local bucket or OOB bucket.
fn ref_bucket(raw: u32, first: usize, count: usize) -> usize {
    let raw = raw as usize;
    if raw >= first && raw - first < count {
        raw - first
    } else {
        count
    }
}

/// Independent Rust reference computing tiles and stable row order.
fn ref_group(ids: &[u32], count: usize, first: usize, bm: usize) -> RefGroup {
    let rows = ids.len();
    let max_t = max_tiles(rows, count, bm).expect("valid max_tiles");
    let words = meta_len(rows, count, bm).expect("valid meta_len");
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); count + 1];
    for (r, &id) in ids.iter().enumerate() {
        buckets[ref_bucket(id, first, count)].push(r as u32);
    }
    let mut tiles = Vec::new();
    let mut order = Vec::with_capacity(rows);
    for (b, list) in buckets.iter().enumerate() {
        let start = order.len();
        let n = list.len();
        for p in 0..n.div_ceil(bm) {
            let off = p * bm;
            let nr = bm.min(n - off);
            tiles.push([b as u32, (start + off) as u32, nr as u32]);
        }
        order.extend_from_slice(list);
    }
    RefGroup {
        tile_count: tiles.len() as u32,
        tiles,
        order,
        max_t,
        words,
    }
}

/// Compares raw kernel metadata buffer against the Rust reference.
fn verify_meta(got: &[u32], want: &RefGroup, bm: usize, rows: usize) -> Result<(), String> {
    if got.len() != want.words {
        return Err(format!("meta len {} != {}", got.len(), want.words));
    }
    let nt = got[0];
    if nt != want.tile_count {
        return Err(format!("tile_count {nt} != {}", want.tile_count));
    }
    if (nt as usize) > want.max_t {
        return Err(format!("tile_count {nt} > max_t {}", want.max_t));
    }
    let mut covered = 0usize;
    for t in 0..nt as usize {
        let at = 1 + 3 * t;
        let desc = [got[at], got[at + 1], got[at + 2]];
        if desc != want.tiles[t] {
            return Err(format!(
                "tile {t}: got {desc:?} != want {:?}",
                want.tiles[t]
            ));
        }
        let nr = desc[2] as usize;
        if nr == 0 || nr > bm {
            return Err(format!("tile {t}: invalid row_count {nr} for bm={bm}"));
        }
        covered += nr;
    }
    if covered != rows {
        return Err(format!("covered rows {covered} != {rows}"));
    }
    let idx_off = 1 + 3 * want.max_t;
    let got_order = &got[idx_off..idx_off + rows];
    if got_order != want.order.as_slice() {
        return Err(format!("row_idx mismatch: first diff at {:?}", {
            got_order.iter().zip(&want.order).position(|(a, b)| a != b)
        }));
    }
    Ok(())
}

/// Generates deterministic mixed expert ids with optional OOB rate.
fn gen_ids(rows: usize, count: usize, first: usize, oob_pct: usize, seed: u64) -> Vec<u32> {
    let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(rows);
    for _ in 0..rows {
        st = st
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let draw = (st >> 33) as usize;
        let id = if draw % 100 < oob_pct {
            match draw % 3 {
                0 if first > 0 => (draw % first) as u32,
                1 => (first + count + (draw % 29)) as u32,
                _ => u32::MAX,
            }
        } else {
            (first + draw % count) as u32
        };
        out.push(id);
    }
    out
}

/// Runs a batch of grouping cases through host-compiled OpenCL kernel.
fn run_cases(tag: &str, cases: &[GroupCase]) -> Vec<Vec<u32>> {
    let out_path = Path::new("/tmp").join(format!(
        "tessera-relu2-{tag}-out-{}.bin",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&out_path);

    let mut drv = format!(
        "{}\nstatic const uint *g_ids; static uint *g_meta; static uint g_rows, g_count, g_first, g_bm, g_max_t;\nstatic void run_one(void) {{ intel_mxfp4_group(g_ids, g_meta, g_rows, g_count, g_first, g_bm, g_max_t); }}\nstatic void exec_case(FILE *fp, const uint *ids, uint rows, uint count, uint first, uint bm, uint max_t, uint words) {{ uint guard = 0xdeadbeefu, *buf = (uint *)malloc((size_t)(words + 2u) * sizeof(uint)); if (!buf) exit(3); for (uint i = 0; i < words + 2u; i++) buf[i] = guard; g_ids = ids; g_meta = buf + 1; g_rows = rows; g_count = count; g_first = first; g_bm = bm; g_max_t = max_t; memset(g_op_tog, 0, sizeof(g_op_tog)); run_grid(count / 16u + 1u < 32u ? count / 16u + 1u : 32u, 1u, MAX_T, run_one); if (buf[0] != guard || buf[words + 1u] != guard) exit(4); if (fwrite(buf + 1, sizeof(uint), words, fp) != words) exit(5); free(buf); }}\nint main(void) {{ FILE *fp = fopen(\"{}\", \"wb\"); if (!fp) return 6;\n",
        group_rt(),
        out_path.display()
    );
    let mut lens = Vec::with_capacity(cases.len());
    for (i, c) in cases.iter().enumerate() {
        let rows = c.ids.len();
        let mt = max_tiles(rows, c.count, c.bm).expect("max_tiles");
        let words = meta_len(rows, c.count, c.bm).expect("meta_len");
        lens.push(words);
        let _ = write!(drv, "    static const uint ids_{i}[] = {{");
        for (j, &v) in c.ids.iter().enumerate() {
            let _ = write!(drv, "{}{v}u", if j > 0 { "," } else { "" });
        }
        let _ = writeln!(
            drv,
            "}}; exec_case(fp, ids_{i}, {rows}u, {}u, {}u, {}u, {mt}u, {words}u);",
            c.count, c.first, c.bm
        );
    }
    drv.push_str("    fclose(fp); return 0;\n}\n");

    run_host_cl(
        tag,
        &[("group", format!("{CL_SHIM}{GROUP_SHIM}{GROUP_KERNEL}"))],
        &drv,
    );
    let raw = std::fs::read(&out_path).expect("read host output");
    let _ = std::fs::remove_file(&out_path);
    assert_eq!(
        raw.len(),
        lens.iter().sum::<usize>() * 4,
        "host output byte length"
    );
    let words_all: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect();
    let mut off = 0usize;
    lens.into_iter()
        .map(|n| {
            let s = words_all[off..off + n].to_vec();
            off += n;
            s
        })
        .collect()
}

impl GroupCase {
    fn new(name: impl Into<String>, ids: Vec<u32>, count: usize, first: usize, bm: usize) -> Self {
        Self {
            name: name.into(),
            ids,
            count,
            first,
            bm,
        }
    }
}

/// Builds the parity matrix across TP1, EP4, and edges.
fn build_cases() -> Vec<GroupCase> {
    let mut cases = Vec::new();
    for rows in [1usize, 10, 17, 170, 255, 256, 257, 512] {
        let ids = gen_ids(rows, 512, 0, 0, 100 + rows as u64);
        cases.push(GroupCase::new(format!("tp1_r{rows}"), ids, 512, 0, 16));
    }
    for first in [128usize, 384] {
        for rows in [1usize, 10, 17, 170, 512] {
            let ids = gen_ids(rows, 128, first, 40, 200 + first as u64 + rows as u64);
            cases.push(GroupCase::new(
                format!("ep4_f{first}_r{rows}"),
                ids,
                128,
                first,
                16,
            ));
        }
    }
    cases.push(GroupCase::new(
        "hot_single_512",
        vec![37u32; 512],
        512,
        0,
        16,
    ));
    let win2 = (0..170)
        .map(|i| if i % 3 == 0 { 260 } else { 511 })
        .collect();
    cases.push(GroupCase::new("empty_win0_hot_win1", win2, 512, 0, 16));
    let rep = (0..512).map(|i| ((i / 5) % 4) as u32 * 120).collect();
    cases.push(GroupCase::new("repeated_sparse_512", rep, 512, 0, 16));
    let oob = (0..170)
        .map(|i| match i % 3 {
            0 => (i % 128) as u32,
            1 => (256 + (i % 50)) as u32,
            _ => u32::MAX,
        })
        .collect();
    cases.push(GroupCase::new("all_oob_ep4", oob, 128, 128, 16));
    cases.push(GroupCase::new("all_oob_tp1", vec![512u32; 17], 512, 0, 16));
    let bnd = (0..170)
        .map(|i| [383, 384, 511, 512, u32::MAX][i % 5])
        .collect();
    cases.push(GroupCase::new("boundary_ep4_f384", bnd, 128, 384, 16));
    let mut exact_bm = vec![0u32; 15];
    exact_bm.extend(std::iter::repeat_n(1, 16));
    exact_bm.extend(std::iter::repeat_n(2, 17));
    cases.push(GroupCase::new("exact_bm_boundaries", exact_bm, 128, 0, 16));
    let mut bm64 = vec![3u32; 63];
    bm64.extend(std::iter::repeat_n(7, 64));
    bm64.extend(std::iter::repeat_n(11, 65));
    bm64.extend(std::iter::repeat_n(500, 130));
    cases.push(GroupCase::new("exact_bm64_super", bm64, 512, 0, 64));
    for rows in [1023usize, 1024, 1025, 5120, 20_480] {
        let ids = gen_ids(rows, 512, 0, 3, rows as u64);
        cases.push(GroupCase::new(format!("piece_r{rows}"), ids, 512, 0, 64));
    }
    let ids = gen_ids(2049, 1400, 40, 10, 7);
    cases.push(GroupCase::new("buckets_1401", ids, 1400, 40, 64));
    let ids = gen_ids(2049, 61, 3, 10, 8);
    cases.push(GroupCase::new("one_short_vector", ids, 61, 3, 16));
    cases
}

/// Runs host-C parity across TP1, EP4, hot, and OOB.
pub fn group_host_parity() {
    let cases = build_cases();
    let outputs = run_cases("group-parity", &cases);
    for (c, got) in cases.iter().zip(&outputs) {
        let want = ref_group(&c.ids, c.count, c.first, c.bm);
        verify_meta(got, &want, c.bm, c.ids.len())
            .unwrap_or_else(|e| panic!("case {}: {e}", c.name));
        // Confirm untouched slack tile words stay at guard value.
        let used_end = 1 + 3 * (want.tile_count as usize);
        let idx_off = 1 + 3 * want.max_t;
        for (i, &w) in got[used_end..idx_off].iter().enumerate() {
            assert_eq!(w, GUARD_WORD, "case {}: slack word {i} clobbered", c.name);
        }
    }
}

/// Negative control verifying one corrupted id breaks parity.
pub fn group_neg_ctrl() {
    let ids = gen_ids(170, 512, 0, 0, 999);
    let mut bad = ids.clone();
    bad[73] = (bad[73] + 1) % 512;
    let cases = vec![
        GroupCase {
            name: "clean".into(),
            ids: ids.clone(),
            count: 512,
            first: 0,
            bm: 16,
        },
        GroupCase {
            name: "corrupt".into(),
            ids: bad,
            count: 512,
            first: 0,
            bm: 16,
        },
    ];
    let outputs = run_cases("group-neg", &cases);
    let want = ref_group(&ids, 512, 0, 16);
    verify_meta(&outputs[0], &want, 16, ids.len()).expect("clean case must pass");
    assert!(
        verify_meta(&outputs[1], &want, 16, ids.len()).is_err(),
        "corrupted id entry must fail parity check"
    );
}

/// Verifies `.ze_info` contains `entry` with exact `slm_size`.
pub(crate) fn assert_ze_slm(text: &str, tag: &str, entry: &str, want: usize) {
    let dir = Path::new("/tmp").join(format!("tessera-relu2-{tag}-slm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("slm out dir");
    let src = dir.join("k.cl");
    std::fs::write(&src, text).expect("write cl");
    let mut cmd = Command::new("ocloc");
    cmd.arg("compile");
    cmd.arg("-file").arg(&src);
    cmd.arg("-device").arg("0xe223");
    cmd.arg("-out_dir").arg(&out);
    cmd.arg("-options").arg("");
    if let Ok(run) = cmd.output() {
        assert!(run.status.success(), "{tag}: ocloc failed");
        let bin = std::fs::read_dir(&out)
            .expect("list out")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "bin"))
            .expect("bin file");
        let mut rd = Command::new("readelf");
        rd.arg("-p").arg(".ze_info").arg(&bin);
        if let Ok(elf) = rd.output() {
            let info = String::from_utf8_lossy(&elf.stdout);
            assert!(info.contains(entry), "{tag}: missing {entry}");
            assert_eq!(ze_fields(&info, "slm_size:"), vec![want], "{tag}: slm_size");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Checks `intel_mxfp4_group` compiles cleanly for `0xe223` without spills.
pub fn group_ze_limits() {
    check_ze_limits(GROUP_KERNEL, "mx4-group");
    assert_ze_slm(GROUP_KERNEL, "grp", GROUP_ENTRY, GROUP_SLM);
}

/// Verifies `max_tiles`, `meta_len`, and `group_draft` contracts.
pub fn group_draft_spec() {
    assert!(
        (
            max_tiles(0, 512, 16),
            max_tiles(170, 512, 0),
            meta_len(0, 512, 16)
        ) == (None, None, None)
    );
    for (r, c, bm) in [
        (0, 512, 16),
        (170, 512, 0),
        (u32::MAX as usize - 10, 8, 16),
        (16, u32::MAX as usize - 10, 16),
        (170, 512, 48),
        (170, 2048, 16),
    ] {
        assert!(group_draft(r, c, 0, bm, T(0)).is_none());
    }
    let u32_form = named("u32").expect("u32 form");
    for (rows, count, first, bm) in [
        (170usize, 512usize, 0usize, 16usize),
        (512, 128, 128, 16),
        (17, 128, 384, 16),
    ] {
        let (d, mt, words) = group_draft(rows, count, first, bm, T(3)).expect("group draft");
        assert_eq!(
            (mt, words, d.len),
            (
                max_tiles(rows, count, bm).unwrap(),
                meta_len(rows, count, bm).unwrap(),
                words
            )
        );
        assert_eq!(
            (d.kernel.name(), d.kernel.order()),
            (GROUP_ENTRY, Order::PerConfig)
        );
        assert_eq!(
            (d.kernel.needs().group_bytes, d.kernel.needs().group_threads),
            (GROUP_SLM, GROUP_THREADS)
        );
        let groups = group_groups(count);
        assert_eq!(
            (groups, d.kernel.shape()),
            (
                (count + 1).div_ceil(16).min(32),
                Some(Shape::grid((groups, 1), GROUP_THREADS))
            )
        );
        assert!(
            d.kernel.accepts(0, u32_form)
                && !d.kernel.accepts(0, F32_FORM)
                && !d.kernel.accepts(1, u32_form)
        );
        assert!(d.kernel.emits(F32_FORM) && !d.kernel.emits(BF16_FORM));
    }
    cases_readable();
}

/// Launch token counts verified on live Intel hardware.
const CARD_MS: [usize; 7] = [1, 2, 3, 4, 5, 8, 16];

/// One host input tensor buffer passed to a card runner.
pub struct CardIn<'a> {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub bytes: &'a [u8],
}

impl<'a> CardIn<'a> {
    pub(crate) fn new(shape: Vec<usize>, dtype: DType, bytes: &'a [u8]) -> Self {
        Self {
            shape,
            dtype,
            bytes,
        }
    }
}

/// Plan, packed weights, and target slot for card execution.
pub struct CardReq<'a> {
    pub plan: Plan,
    pub w_bytes: &'a [u8],
    pub inputs: Vec<CardIn<'a>>,
    pub step_idx: usize,
    pub read_slot: Slot,
}

/// Runs one card parity suite on Intel GPU.
#[macro_export]
macro_rules! run_card_test {
    ($parity:path) => {{
        $parity(|req: $crate::testutil::group::CardReq<'_>| {
            use ::tessera_run::Run as _;
            let cfg = $crate::testutil::group::card_settings();
            let mut run = ::tessera_run_device::open(req.plan, &cfg).expect("open");
            run.load_packed(0, req.w_bytes).expect("load_packed");
            let ins: ::std::vec::Vec<_> = req
                .inputs
                .iter()
                .map(|i| ::tessera_interp::Tensor::from_bytes(i.shape.clone(), i.dtype, i.bytes))
                .collect();
            let views: ::std::vec::Vec<_> =
                ins.iter().map(::tessera_interp::Tensor::view).collect();
            run.feed(&views).expect("feed");
            run.submit(0..run.plan().steps.len()).expect("submit");
            let mut out = vec![0u8; req.read_slot.bytes()];
            run.held_mut()
                .download(req.read_slot, 0, &mut out)
                .expect("download");
            let s = req.step_idx;
            let _ = run.repeat(s, 5).expect("warmup");
            let us = run.repeat(s, 50).expect("timed") * 1e6;
            (out, us)
        });
    }};
}

/// Settings targeting the Intel GPU backend.
pub fn card_settings() -> Settings {
    Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    }
}

/// True when `step_idx` write slot survives later steps untouched.
pub(crate) fn step_readable(plan: &Plan, step_idx: usize) -> bool {
    let slot = plan.steps[step_idx].write;
    let end = |s: &Slot| s.offset + s.bytes();
    let after = plan.steps[step_idx + 1..].iter();
    let mut writes = after.flat_map(|s| s.also.iter().chain([&s.write]));
    writes.all(|w| w.buffer != slot.buffer || end(w) <= slot.offset || end(&slot) <= w.offset)
}

/// Extracts rule preprocessor defines preceding the shared header guard.
pub(crate) fn step_defs(step: &Step) -> Vec<String> {
    let Source::Fixed { text, .. } = step.kernel.source() else {
        return vec!["<made>".into()];
    };
    text.0
        .iter()
        .flat_map(|t| t.lines())
        .take_while(|l| !l.contains("INTEL_RELU2_COMMON") && !l.contains("INTEL_RELU2_GROUP"))
        .filter(|l| l.starts_with("#define ") && !l.starts_with("#define PF_ENTRY"))
        .map(str::to_string)
        .collect()
}

/// Serializes floats as little-endian BF16 or F32 bytes.
pub(crate) fn floats_bytes(vals: &[f32], bf16: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * if bf16 { 2 } else { 4 });
    for &v in vals {
        if bf16 {
            out.extend_from_slice(&f2bf(v).to_le_bytes());
        } else {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Serializes u32 indices as little-endian bytes.
pub(crate) fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Packs fast deterministic MXFP4 bytes for large card shapes.
pub(crate) fn pack_mx4_fast(count: usize, stride: usize, k: usize, seed: u64) -> Vec<u8> {
    let blks = count * stride * (k / 32);
    let mut out = vec![0u8; blks * 17];
    let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
    for blk in out.as_chunks_mut::<17>().0 {
        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        blk[0] = 123 + ((st >> 56) as u8 % 7);
        for pair in blk[1..].as_chunks_mut::<8>().0 {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *pair = st.to_le_bytes();
        }
    }
    out
}

/// Generates deterministic floats in `[-scale, scale]`.
pub(crate) fn gen_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut st = seed ^ 0xd1b5_4a32_d192_ed03;
    (0..len)
        .map(|_| {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Appends one graph node and returns its identifier.
pub(crate) fn push_node(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

/// Appends a typed graph node from shape slice.
pub(crate) fn add_ty(
    g: &mut Graph,
    op: Op,
    args: Vec<NodeId>,
    sh: &[&DimExpr],
    dt: DType,
) -> NodeId {
    let dims: Vec<DimExpr> = sh.iter().map(|&d| d.clone()).collect();
    push_node(g, op, args, TensorType::new(dims, dt))
}

/// Appends one F32 row-stage node.
pub(crate) fn add_row(g: &mut Graph, st: Stage, args: Vec<NodeId>, sh: &[&DimExpr]) -> NodeId {
    add_ty(g, Op::Row(Row(vec![st])), args, sh, DType::F32)
}

/// Appends one F32 weight node with optional EP split.
pub(crate) fn add_weight(g: &mut Graph, name: &str, sh: &[&DimExpr], ep4: bool) -> NodeId {
    let dims: Vec<DimExpr> = sh.iter().map(|&d| d.clone()).collect();
    let mut ty = TensorType::new(dims, DType::F32);
    if ep4 {
        ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    let idx = g.weights.len() as u32;
    g.weights.push(Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), vec![], ty)
}

/// Appends optional softcap plus squared ReLU chain.
pub(crate) fn add_relu2(g: &mut Graph, mut cur: NodeId, sh: &[&DimExpr], clamp: f32) -> NodeId {
    if clamp > 0.0 {
        for st in [
            Stage::Scale(1.0 / clamp),
            Stage::Act(Act::Tanh),
            Stage::Scale(clamp),
        ] {
            cur = add_row(g, st, vec![cur], sh);
        }
    }
    let rl = add_row(g, Stage::Act(Act::Relu), vec![cur], sh);
    add_row(g, Stage::Mul, vec![rl, rl], sh)
}

/// Signature of one lowered step: rule, entry, defines, covers.
pub(crate) type StepSig = (String, String, Vec<String>, Vec<u32>);

/// Extracts sorted lowering signature from one plan step.
pub(crate) fn sig_of(step: &Step) -> StepSig {
    let mut cov: Vec<u32> = step.covers.iter().map(|n| n.0).collect();
    cov.sort_unstable();
    (
        step.rule.to_string(),
        step.kernel.entry().to_string(),
        step_defs(step),
        cov,
    )
}

/// Realistic MoE producer and consumer graph for lowering invariance.
pub(crate) fn make_moe(
    dims: [u64; 4],
    ep: bool,
    use_exp: bool,
    ranked: bool,
) -> (Graph, [NodeId; 4]) {
    let [n_up, k_up, n_dn, top_k] = dims;
    let r = DimExpr::from(Rows);
    let [hid, ex, tk, h, f, nd] = [3072u64, 512, top_k, k_up, n_up, n_dn].map(DimExpr::Const);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 256)]);
    let rin = add_ty(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        &[&r, &hid],
        DType::F32,
    );
    let w_dp = add_weight(&mut g, "down_proj", &[&h, &hid], false);
    let lat = add_ty(&mut g, Op::Matmul, vec![rin, w_dp], &[&r, &h], DType::F32);
    let w_rt = add_weight(&mut g, "router", &[&ex, &hid], false);
    let log = add_ty(&mut g, Op::Matmul, vec![rin, w_rt], &[&r, &ex], DType::F32);
    let sc = add_row(&mut g, Stage::Act(Act::Sigmoid), vec![log], &[&r, &ex]);
    let rb = add_weight(&mut g, "router_bias", &[&ex], false);
    let keys = add_row(&mut g, Stage::Add, vec![sc, rb], &[&r, &ex]);
    let tk_op = Op::Select(Select::TopK { k: tk.clone() });
    let ids = add_ty(&mut g, tk_op, vec![keys], &[&r, &tk], DType::U32);
    let tkn = add_ty(
        &mut g,
        Op::Select(Select::Take),
        vec![sc, ids],
        &[&r, &tk],
        DType::F32,
    );
    let us = add_row(&mut g, Stage::UnitSum, vec![tkn], &[&r, &tk]);
    let gates = add_row(&mut g, Stage::Scale(3.16), vec![us], &[&r, &tk]);
    let x_up = if use_exp {
        let one = DimExpr::Const(1);
        let s1 = vec![r.clone(), one.clone(), h.clone()];
        let xr = add_ty(
            &mut g,
            Op::View(View::Reshape(GShape(s1))),
            vec![lat],
            &[&r, &one, &h],
            DType::F32,
        );
        let ev = View::Expand {
            axis: 1,
            to: tk.clone(),
        };
        add_ty(&mut g, Op::View(ev), vec![xr], &[&r, &tk, &h], DType::F32)
    } else {
        lat
    };
    let w_up = add_weight(&mut g, "w_up", &[&ex, &f, &h], ep);
    let w_ug = add_ty(
        &mut g,
        Op::Select(Select::Gather),
        vec![w_up, ids],
        &[&r, &tk, &f, &h],
        DType::F32,
    );
    let up = add_ty(
        &mut g,
        Op::Matmul,
        vec![x_up, w_ug],
        &[&r, &tk, &f],
        DType::F32,
    );
    let sq = add_relu2(&mut g, up, &[&r, &tk, &f], 16.0);
    let w_dn = add_weight(&mut g, "w_dn", &[&ex, &nd, &f], ep);
    let w_dg = add_ty(
        &mut g,
        Op::Select(Select::Gather),
        vec![w_dn, ids],
        &[&r, &tk, &nd, &f],
        DType::F32,
    );
    let dn = add_ty(
        &mut g,
        Op::Matmul,
        vec![sq, w_dg],
        &[&r, &tk, &nd],
        DType::F32,
    );
    let mx = add_ty(&mut g, Op::Mix(1), vec![dn, gates], &[&r, &nd], DType::F32);
    let red = if ranked {
        let ar = add_row(&mut g, Stage::AllReduce, vec![mx], &[&r, &nd]);
        g.nodes[ar.0 as usize].numerics = Some(Numerics::pinned(DType::Bf16));
        ar
    } else {
        mx
    };
    let rn_g = add_weight(&mut g, "routed_norm", &[&nd], false);
    let nrm = add_row(
        &mut g,
        Stage::RmsNorm { eps: 1e-5 },
        vec![red, rn_g],
        &[&r, &nd],
    );
    let w_p = add_weight(&mut g, "up_proj", &[&hid, &nd], false);
    let out = add_ty(&mut g, Op::Matmul, vec![nrm, w_p], &[&r, &hid], DType::F32);
    g.regions.push(Region {
        kind: Composite::Moe,
        start: x_up,
        end: NodeId(mx.0 + 1),
        inputs: vec![lat, ids, gates],
        outputs: vec![mx],
        named: None,
    });
    let inputs = vec![Port {
        role: Role::Logits,
        ty: TensorType::new(vec![r, hid], DType::F32),
    }];
    let outputs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    (g, [up, sq, dn, mx])
}

/// Builds a Nano up+clamped_relu2 graph exercising `intel_mxfp4_group`.
fn group_card_graph(bf16: bool) -> Graph {
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let r = DimExpr::from(Rows);
    let [ex, tk, h, f] = [512u64, 10, 768, 1024].map(DimExpr::Const);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 64)]);
    let x = add_ty(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        &[&r, &h],
        dt,
    );
    let ids = add_ty(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        vec![],
        &[&r, &tk],
        DType::U32,
    );
    let w = add_weight(&mut g, "w_up", &[&ex, &f, &h], false);
    let gat = Op::Select(Select::Gather);
    let wp = add_ty(&mut g, gat, vec![w, ids], &[&r, &tk, &f, &h], DType::F32);
    let cur = add_ty(&mut g, Op::Matmul, vec![x, wp], &[&r, &tk, &f], DType::F32);
    let out = add_relu2(&mut g, cur, &[&r, &tk, &f], 16.0);
    let inputs = vec![
        Port {
            role: Role::Logits,
            ty: TensorType::new(vec![r.clone(), h], dt),
        },
        Port {
            role: Role::Picks,
            ty: TensorType::new(vec![r, tk], DType::U32),
        },
    ];
    let outputs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

fn group_card_plan(bf16: bool, m: usize, force_pf: bool) -> Plan {
    let g = group_card_graph(bf16);
    let mx4 = named("mxfp4").expect("mxfp4");
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let pins = tessera_lower::Pins::all(mx4)
        .activations(form)
        .outputs(form);
    let dev = Device::default()
        .on(b70_platform())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let early = "intel_lined_mxfp4:pf_min_rows=1";
    let dev = with_knobs(dev, if force_pf { early } else { "" });
    lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower group card")
}

fn group_bm(plan: &Plan) -> usize {
    let launches = plan.steps[0].launches();
    match &launches[0].args[5] {
        Arg::Value(b) => u32::from_le_bytes(b[..4].try_into().unwrap()) as usize,
        other => panic!("expected bm scalar, got {other:?}"),
    }
}

/// Verifies every group card case lowers cleanly and stays readable.
fn cases_readable() {
    let wb = 512 * 1024 * 24 * 17;
    for (bf16, dt) in [(true, DType::Bf16), (false, DType::F32)] {
        for &m in &CARD_MS {
            let p = group_card_plan(bf16, m, true);
            assert_eq!(
                (p.steps[0].kernel.name(), p.order()),
                (GROUP_ENTRY, Order::PerConfig)
            );
            assert!(step_readable(&p, 0), "bf16={bf16} m={m}");
            let (in0, in1) = (p.inputs[0], p.inputs[1]);
            assert_eq!(
                (in0.form.dtype(), in0.len, in1.form.dtype(), in1.len),
                (dt, m * 768, DType::U32, m * 10)
            );
            assert_eq!(p.weights[0].bytes(), wb);
        }
        for m in [65usize, 66, 100, 128] {
            let p = group_card_plan(bf16, m, false);
            assert_eq!(
                (p.steps[0].kernel.name(), p.order()),
                (GROUP_ENTRY, Order::PerConfig)
            );
            assert!(step_readable(&p, 0), "pf bf16={bf16} m={m}");
        }
    }
}

/// Runs `intel_mxfp4_group` on live hardware, checking bits and timing.
pub fn card_parity(exec: fn(CardReq<'_>) -> (Vec<u8>, f64)) {
    let w_bytes = pack_mx4_fast(512, 1024, 768, 0x51a0);
    for bf16 in [true, false] {
        let dt = if bf16 { DType::Bf16 } else { DType::F32 };
        let tag = if bf16 { "bf16" } else { "f32" };
        let x_all = vec![0.125f32; 16 * 768];
        let ids_all = gen_ids(16 * 10, 512, 0, 5, 0x7701 + u64::from(bf16));
        for &m in &CARD_MS {
            let rows = m * 10;
            let plan = group_card_plan(bf16, m, true);
            assert_eq!(plan.steps[0].kernel.name(), GROUP_ENTRY);
            let bm = group_bm(&plan);
            let slot = plan.steps[0].write;
            let xb = floats_bytes(&x_all[..m * 768], bf16);
            let ib = u32_bytes(&ids_all[..rows]);
            let run_once = || {
                exec(CardReq {
                    plan: group_card_plan(bf16, m, true),
                    w_bytes: &w_bytes,
                    inputs: vec![
                        CardIn::new(vec![m, 768], dt, &xb),
                        CardIn::new(vec![m, 10], DType::U32, &ib),
                    ],
                    step_idx: 0,
                    read_slot: slot,
                })
            };
            let (raw, us) = run_once();
            let (raw2, _) = run_once();
            assert_eq!(raw, raw2, "group {tag} m={m} deterministic bits");
            let words: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect();
            let want = ref_group(&ids_all[..rows], 512, 0, bm);
            verify_meta(&words, &want, bm, rows)
                .unwrap_or_else(|e| panic!("group card {tag} m={m}: {e}"));
            let moved = (rows + 1 + 3 * want.tile_count as usize + rows) * 4;
            let gbps = (moved as f64) / (us * 1e3);
            println!("intel_mxfp4_group {tag} m={m}: {us:.1} us/launch, {gbps:.1} GB/s PASS");
        }
    }
}
