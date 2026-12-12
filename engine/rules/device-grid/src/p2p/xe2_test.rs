//! Intel Xe2 P2P V2 gates: dispatch, determinism, pair tree, `ocloc`.
use super::topo::*;
use super::v2::*;
use super::*;
use std::{collections::BTreeMap, path::Path, process::Command};
use tessera_lower::Knobs;
use tessera_mem::DType;
const V2_ENTRIES: [&str; 8] = [
    ONESHOT_V2_ENTRY,
    ONESHOT_V2_BF16_ENTRY,
    ONESHOT_PAIR_V2_ENTRY,
    ONESHOT_PAIR_V2_BF16_ENTRY,
    RS_V2_ENTRY,
    RS_V2_BF16_ENTRY,
    GR_V2_ENTRY,
    GR_V2_BF16_ENTRY,
];
const FENCES: [&str; 2] = ["fence.ugm.evict.sysrel", "fence.ugm.invalidate.gpus"];
const UC2: [&str; 2] = ["load.ugm.d32x2.a64.uc.uc", "store.ugm.d32x2.a64.uc.uc"];
const UC4: [&str; 2] = ["load.ugm.d32x4.a64.uc.uc", "store.ugm.d32x4.a64.uc.uc"];
/// One rank's pair-tree total, in the kernels' operand order.
fn pair_view(x: &[Vec<f32>], me: usize, wire: DType, io: bool) -> Vec<f32> {
    let (intra, cross) = (me ^ 1, me ^ 2);
    (0..x[0].len())
        .map(|i| {
            let lo = wire_round(x[me][i], wire) + wire_round(x[intra][i], wire);
            let hi = wire_round(x[cross][i], wire) + wire_round(x[cross ^ 1][i], wire);
            // Leaders add the low pair first, both ranks alike.
            let (a, b) = if (me & 2) == 0 { (lo, hi) } else { (hi, lo) };
            io_round(a + b, io)
        })
        .collect()
}
/// Reference `((r0 + r1) + (r2 + r3))` directly from rank 0..4.
fn ref_tree_sum(ranks: &[Vec<f32>; 4], wire: DType, io: bool) -> Vec<f32> {
    (0..ranks[0].len())
        .map(|i| {
            let [r0, r1, r2, r3] = std::array::from_fn(|r| wire_round(ranks[r][i], wire));
            io_round((r0 + r1) + (r2 + r3), io)
        })
        .collect()
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
/// bf16 round-to-nearest-even, as `to_bf16_one` does.
fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    let h = if b & 0x7fff_ffff > 0x7f80_0000 {
        (b >> 16) | 0x0040
    } else {
        (b + 0x7fff + ((b >> 16) & 1)) >> 16
    };
    f32::from_bits((h & 0xffff) << 16)
}
fn wire_round(x: f32, wire: DType) -> f32 {
    if wire == DType::F32 { x } else { bf16_round(x) }
}
fn io_round(x: f32, io_bf16: bool) -> f32 {
    if io_bf16 { bf16_round(x) } else { x }
}
struct XorShift(u64);
impl XorShift {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn next_f32(&mut self) -> f32 {
        // Span signs and exponents to stress rounding ties.
        let bits = self.next_u32();
        let sign = if bits & 1 == 0 { 1.0f32 } else { -1.0f32 };
        let exp = ((bits >> 1) & 15) as i32 - 7;
        let mant = ((bits >> 5) & 0x3ff) as f32 / 1024.0 + 1.0;
        sign * mant * 2.0f32.powi(exp)
    }
}
/// Host mirror of `sum_body`'s balanced scatter step.
fn chunk_step(total: u32, cap: u32, scatter: bool) -> u32 {
    if !scatter || total <= cap {
        return cap;
    }
    let nc = total / cap + if total.is_multiple_of(cap) { 0 } else { 1 };
    let bal = total / nc + if total.is_multiple_of(nc) { 0 } else { 1 };
    let st = (bal + 15) & !15u32;
    if (16..=cap).contains(&st) { st } else { cap }
}
#[test]
fn kill_switch_defaults() {
    for raw in [None, Some(""), Some("0"), Some("false")] {
        assert!(intel_v2_enabled_from(raw), "{raw:?} keeps V2");
    }
    for raw in ["1", "true", "TRUE", " yes ", "on"].map(Some) {
        assert!(!intel_v2_enabled_from(raw), "{raw:?} disables V2");
    }
    assert!(pair_v2_enabled_from(None));
    assert!(pair_v2_enabled_from(Some("0")));
    assert!(!pair_v2_enabled_from(Some("1")));
    assert!(!pair_v2_enabled_from(Some(" yes ")));
}
#[test]
fn v2_dispatch_gates() {
    // Decode (m=1), DFlash verify (m=16), batched decode (m=32) -> oneshot_v2.
    let (r4, b16) = (4u32, DType::Bf16);
    for hidden in [2560usize, 4096] {
        for rows in [1usize, 16, 32] {
            let elems = rows * hidden;
            let bytes = elems * 2;
            let (s, g) = pick(bytes, bytes, 4, Schedule::Auto, CROSS);
            let (sched, grid) = intel_sched(true, s, g, 4, bytes, ONE_SHOT_MAX);
            for wire in [DType::Bf16, DType::F32] {
                assert!(use_oneshot_v2(true, r4, wire, sched, grid, elems));
            }
            assert!(!use_oneshot_v2(false, r4, b16, sched, grid, elems));
            // The pair bit only rides payloads past the size gate.
            let p = pair_sched(Topo::Pair, r4, b16, bytes, sched, grid, false);
            let gated = bytes >= PAIR_MIN_BYTES;
            assert_eq!(p & SCHED_PAIR != 0, gated, "rows={rows} pair bit");
            let flat = use_oneshot_v2(true, r4, b16, p, grid, elems);
            assert_eq!(flat, !gated);
            let pair = use_oneshot_v2_pair(true, r4, b16, p, grid, elems);
            assert_eq!(pair, gated);
            assert!(!use_oneshot_v2_pair(false, r4, b16, p, grid, elems));
            // A flat `sched` never reaches the pair kernel.
            assert!(!use_oneshot_v2_pair(true, r4, b16, sched, grid, elems));
        }
    }
    // Wire/rank/grid/capacity exclusions.
    assert!(!use_oneshot_v2(true, r4, DType::F16, 4, 1, 4096));
    assert!(!use_oneshot_v2(true, r4, DType::Fp8, 4, 1, 4096));
    assert!(!use_oneshot_v2(true, 2, b16, 4, 1, 4096));
    assert!(!use_oneshot_v2(true, 8, b16, 4, 1, 4096));
    assert!(!use_oneshot_v2(true, r4, b16, 4, LARGE_GRID, 4096));
    assert!(!use_oneshot_v2(true, r4, b16, 4, 1, slot_elems(b16) + 1));
    // A bf16 pair partial must fit the slot payload.
    let ps = 4 | SCHED_PAIR;
    for (wire, elems, grid, want) in [
        (b16, MAX_FLOATS + 1, 1u32, false),
        (b16, MAX_FLOATS, 1, true),
        (DType::F32, MAX_FLOATS, 1, true),
        (DType::F32, MAX_FLOATS, LARGE_GRID, false),
        (DType::Fp8, 4096, 1, false),
    ] {
        let pair = use_oneshot_v2_pair(true, r4, wire, ps, grid, elems);
        assert_eq!(pair, want, "{wire:?} g{grid}");
    }
    assert!(!use_oneshot_v2_pair(true, 2, b16, ps, 1, 4096));
    // Prefill m=4096 SP: reduce_scatter and gather_rows on 4096x4096.
    let total = (4096usize * 4096 * 2) as u64;
    let shard = (1024usize * 4096 * 2) as u64;
    let (from, to) = (0x1000_0000u64, 0x2000_0000u64);
    let (al, fp8) = (true, DType::Fp8);
    assert!(use_rs_v2(true, r4, b16, al, (from, total), (to, shard)));
    assert!(use_gr_v2(true, r4, b16, al, (from, shard), (to, total)));
    // Kill switch, uneven shard, unsupported wire, or aliasing decline.
    assert!(!use_rs_v2(false, r4, b16, al, (from, total), (to, shard)));
    assert!(!use_rs_v2(true, r4, b16, false, (from, total), (to, shard)));
    assert!(!use_rs_v2(true, r4, fp8, al, (from, total), (to, shard)));
    let alias = (from + shard, shard);
    assert!(!use_rs_v2(true, r4, b16, al, (from, total), alias));
    assert!(!use_gr_v2(true, r4, b16, al, (from, shard), (from, total)));
    assert!(ranges_overlap(100, 50, 149, 10));
    assert!(!ranges_overlap(100, 50, 150, 10));
    assert!(!ranges_overlap(100, 0, 100, 10));
}
#[test]
fn pair_tree_bit_exact() {
    let mut rng = XorShift(0x2545_f491_4f6c_dd1d);
    // Adversarial cancellation rows pin the tree's exact operand order.
    let pi = std::f32::consts::PI;
    let adv: [Vec<f32>; 4] = [
        vec![1e7, -1e7, 1.0, 0.125, -0.0, 1e-6, pi, 65504.0],
        vec![-1e7, 1.0, 1e7, -0.125, 0.0, 1e7, -pi, -65504.0],
        vec![1.0, 1e7, -1e7, 1e-5, -0.0, -1e7, 1e-3, 1.0],
        vec![0.5, -0.5, 0.25, -1e-5, -0.0, 2e-6, -1e-3, 0.5],
    ];
    // Odd tails, the decode width, and the largest f32-partial payload.
    let wide = [2559usize, 2560, 2561, 4096];
    let big = [(16usize, 2560usize), (32, 4096), (4096, 16)];
    let cases: Vec<[Vec<f32>; 4]> = (1..=13usize)
        .map(|c| (1, c))
        .chain(wide.iter().map(|&c| (1, c)))
        .chain(big)
        .map(|(r, c)| std::array::from_fn(|_| (0..r * c).map(|_| rng.next_f32()).collect()))
        .collect();
    for data in std::iter::once(adv).chain(cases) {
        for wire in [DType::Bf16, DType::F32] {
            for io in [false, true] {
                let want = bits(&ref_tree_sum(&data, wire, io));
                for me in 0..4usize {
                    let got = bits(&pair_view(&data, me, wire, io));
                    assert_eq!(got, want, "{wire:?} io{io} r{me}");
                }
            }
        }
    }
}
#[test]
fn intel_topo_pair_default() {
    // Unset knob: 4-rank Intel with pair_v2 auto-activates the pair tree.
    for (o, i, r, v2, want) in [
        (None, true, 4u32, true, Topo::Pair),
        (None, true, 4, false, Topo::Flat),
        (None, false, 4, true, Topo::Flat),
        (None, true, 2, true, Topo::Flat),
    ] {
        assert_eq!(resolve_intel_topo(Topo::Flat, o, i, r, v2), want);
    }
    // Explicit knob overrides always win.
    let (off, on) = (Some(Topo::Flat), Some(Topo::Pair));
    let topo_of = |o, i, pair| resolve_intel_topo(Topo::Flat, o, i, 4, pair);
    assert_eq!(topo_of(off, true, true), Topo::Flat);
    assert_eq!(topo_of(on, false, false), Topo::Pair);
}
#[test]
fn v2_source_invariants() {
    // Lean tail waits are sound while peer reads stay UC.
    let (intel, cuda) = (intel_source(), source());
    for entry in V2_ENTRIES {
        assert!(intel.contains(entry), "{entry} missing from Intel source");
        assert!(!cuda.contains(entry), "{entry} leaked into CUDA source");
    }
    assert!(intel.contains("if (!acks && !lean) fence_acq();"));
    let src = include_str!("intel_v2.kernel");
    assert!(src.contains("if (!acks && !lean) fence_acq();"));
    for helper in ["load_u4_at", "load_fresh_u2_at", "load_fresh_f32"] {
        assert!(src.contains(helper), "UC peer read {helper}");
    }
    assert!(!src.contains("vload4(") && !src.contains("vload2("));
    let peers = "areas[me ^ 2u] + off_me, areas[me ^ 3u] + off_me, areas[me ^ 1u] + off_me";
    assert!(intel.contains(peers));
    let add4 = "low ? add4(p_me_lo, p_oth_lo) : add4(p_oth_lo, p_me_lo)";
    assert!(intel.contains(add4));
}
type ZeInfo = BTreeMap<String, BTreeMap<String, u64>>;
/// Parses the `.ze_info` resource strings into `name -> key -> value`.
fn parse_ze_info(text: &str) -> ZeInfo {
    let mut out: ZeInfo = BTreeMap::new();
    let mut cur = String::new();
    for line in text.lines() {
        let body = line.find(']').map_or(line, |i| &line[i + 1..]).trim();
        let Some((k, v)) = body.split_once(':') else {
            continue;
        };
        let key = k.trim().trim_start_matches('-').trim();
        let val = v.trim().trim_end_matches("\\n").trim().trim_matches('\'');
        if key.eq_ignore_ascii_case("name") {
            cur = val.to_string();
            out.entry(cur.clone()).or_default();
            continue;
        }
        let Ok(n) = val.parse::<u64>() else { continue };
        if !cur.is_empty() {
            let e = out.entry(cur.clone()).or_default();
            e.insert(key.to_string(), n);
        }
    }
    out
}
fn compile_log(out: &std::process::Output) -> String {
    let o = String::from_utf8_lossy(&out.stdout);
    let e = String::from_utf8_lossy(&out.stderr);
    format!("{o}{e}")
}
/// Compiles and disassembles Intel P2P for `0xe223`.
fn compile_and_disasm() -> Option<(ZeInfo, BTreeMap<String, String>)> {
    for tool in ["ocloc", "readelf"] {
        if Command::new(tool).arg("--version").output().is_err() {
            eprintln!("{tool} absent, skipping the Intel P2P compile gate");
            return None;
        }
    }
    let pid = std::process::id();
    let dir = Path::new("/tmp");
    let src = dir.join(format!("p2p_intel_gate_{pid}.cl"));
    let out = dir.join(format!("p2p_intel_gate_{pid}"));
    let dump_dir = dir.join(format!("p2p_intel_dis_{pid}"));
    let _ = std::fs::remove_dir_all(&dump_dir);
    std::fs::create_dir_all(&dump_dir).expect("mkdir disasm");
    std::fs::write(&src, intel_source()).expect("write cl");
    let bin = format!("{}_bmg.bin", out.to_str().unwrap());
    let (s, o) = (src.to_str().unwrap(), out.to_str().unwrap());
    let d = dump_dir.to_str().unwrap();
    let cp = format!("compile -file {s} -device 0xe223 -output {o} -options -cl-std=CL2.0");
    let args = cp.split_whitespace();
    let build = Command::new("ocloc").args(args).output().expect("ocloc");
    let ok = build.status.success();
    let log = compile_log(&build);
    let mut asms = BTreeMap::new();
    let text = if ok {
        let args = ["-p", ".ze_info", &bin];
        let mut cmd = Command::new("readelf");
        let dump = cmd.args(args).output().expect("readelf");
        let dis = format!("disasm -file {bin} -device 0xe223 -dump {d} -q");
        let dargs = dis.split_whitespace();
        let asm = Command::new("ocloc").args(dargs).output().expect("disasm");
        assert!(asm.status.success(), "no asm:\n{}", compile_log(&asm));
        let legacy = [BF16_ENTRY, SUM_NORM_BF16_ENTRY];
        for entry in V2_ENTRIES.iter().chain(legacy.iter()) {
            let name = format!(".text.{entry}.asm");
            if let Ok(text) = std::fs::read_to_string(dump_dir.join(name)) {
                asms.insert(entry.to_string(), text);
            }
        }
        String::from_utf8_lossy(&dump.stdout).into_owned()
    } else {
        String::new()
    };
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&bin);
    let _ = std::fs::remove_file(format!("{}_bmg.spv", out.display()));
    let _ = std::fs::remove_dir_all(&dump_dir);
    assert!(ok, "ocloc failed:\n{log}");
    assert!(!log.contains("warning:"), "ocloc warning:\n{log}");
    Some((parse_ze_info(&text), asms))
}
#[test]
fn entries_compile_clean() {
    let Some((info, asms)) = compile_and_disasm() else {
        return;
    };
    // Xe2 budgets, zero warnings, and coherent LSC ops per kernel.
    for (entry, k) in &info {
        if !k.contains_key("grf_count") {
            continue;
        }
        let field = |key: &str, alt: Option<&str>| {
            let hit = k.get(key).or_else(|| alt.and_then(|a| k.get(a)));
            hit.copied().unwrap_or(0)
        };
        let grf = field("grf_count", None);
        let spill = field("spill_size", Some("spill_mem_size"));
        let scratch = field("scratch_mem_size", None);
        let slm = field("slm_size", None);
        eprintln!("{entry}: grf={grf} spill={spill} scratch={scratch} slm={slm}");
        assert!(grf <= 128, "{entry} grf={grf}");
        assert_eq!(spill, 0, "{entry} spill={spill}");
        assert_eq!(scratch, 0, "{entry} scratch={scratch}");
        assert!(slm <= 65536, "{entry} slm={slm}");
        if V2_ENTRIES.contains(&entry.as_str()) {
            assert_eq!(field("simd_size", None), 32, "{entry} not SIMD32");
        }
    }
    for entry in V2_ENTRIES {
        assert!(info.contains_key(entry), "missing {entry} in ze_info");
    }
    assert!(info.len() >= 25, "ze_info kernel count drifted");
    // Coherent LSC ops pin the per-call fence diet.
    let want = |entry: &str, op: &str, times: Option<usize>| {
        let hint = format!("missing disasm {entry}");
        let asm = asms.get(entry).unwrap_or_else(|| panic!("{hint}"));
        if !matches!(times, Some(0)) {
            assert!(asm.contains(op), "{entry} lacks {op}");
        }
        if let Some(times) = times {
            assert_eq!(asm.matches(op).count(), times, "{entry} {op}x{times}");
        }
    };
    for entry in [BF16_ENTRY, SUM_NORM_BF16_ENTRY] {
        for op in FENCES.iter().chain(UC2.iter()) {
            want(entry, op, None);
        }
    }
    for entry in [ONESHOT_V2_BF16_ENTRY, RS_V2_BF16_ENTRY, GR_V2_BF16_ENTRY] {
        for op in FENCES {
            want(entry, op, Some(1));
        }
        for op in UC4 {
            want(entry, op, None);
        }
    }
    // The pair tree publishes three times per call.
    for op in UC4.iter().chain(UC2.iter()) {
        want(ONESHOT_PAIR_V2_BF16_ENTRY, op, None);
    }
    let pair = ONESHOT_PAIR_V2_BF16_ENTRY;
    want(pair, FENCES[0], Some(3));
    want(pair, FENCES[1], Some(0));
}
#[test]
fn pair_tree_gates() {
    // Four ranks, one CTA, one-shot, f32 or bf16.
    let (p, ft) = (Topo::Pair, Topo::Flat);
    let (w8, w2, w4) = (DType::Fp8, DType::Bf16, DType::F32);
    let (m, lg) = (PAIR_MIN_BYTES, LARGE_GRID);
    for (t, r, w, b, s, g, f, want) in [
        (p, 4u32, w8, m, 4u32, 1u32, false, 4u32),
        (p, 4, w8, m, 4, 1, true, 4),
        (p, 8, w2, m, 4, 1, false, 4),
        (p, 4, w2, m, 4, lg, false, 4),
        (p, 4, w4, m, 2, 1, false, 2),
        (ft, 4, w2, m, 4, 1, false, 4),
        (p, 4, w4, 4096 * 4, 4, 1, false, 4),
        (p, 4, w4, m - 1, 4, 1, false, 4),
        (ft, 4, w4, m, 4, 1, true, 4),
    ] {
        assert_eq!(pair_sched(t, r, w, b, s, g, f), want);
    }
    // The bit rides past the gate, overrides skip it.
    for f in [false, true] {
        let (b1, b2) = if f { (8192, 1024) } else { (m, m) };
        assert_eq!(pair_sched(p, 4, w4, b1, 4, 1, f), 4 | SCHED_PAIR);
        assert_eq!(pair_sched(p, 4, w2, b2, 4, 1, f), 4 | SCHED_PAIR);
    }
    assert!(!pair_wire(w8));
    assert!(!pair_ok(p, 4, w8, m, 4, 1, false));
    // The Intel source carries the helpers the tree rides on.
    let intel = intel_source();
    assert!(intel.contains(PAIR_TREE_FN));
    assert!(intel.contains(PAIR_EXCHANGE_FN));
    assert!(intel.contains("SCHED_PAIR"));
    assert!(source().contains(PAIR_EXCHANGE_FN));
    assert!(intel.contains("(sched & SCHED_PAIR)"));
    assert!(intel.contains("fused_pair"));
}
#[test]
fn topo_knob_fused_sum() {
    let mut knobs = Knobs::default();
    assert_eq!(resolve_knobs(&knobs, "0xe223").topo, Topo::Flat);
    // `topo=1` selects the pair tree for the whole group.
    knobs.parse("p2p_sum:topo=1").unwrap();
    assert_eq!(resolve_knobs(&knobs, "0xe223").topo, Topo::Pair);
    assert_eq!(resolve_knobs(&knobs, "sm_121").topo, Topo::Pair);
    // The override is recorded group-wide for the size-gate bypass.
    let resolved = resolve_knobs(&knobs, "0xe223");
    assert_eq!(resolved.topo_override, Some(Topo::Pair));
    // A chip-scoped override cannot split the group's protocol.
    knobs.parse("p2p_sum:topo=0,chip=0xe223").unwrap();
    assert_eq!(resolve_knobs(&knobs, "0xe223").topo, Topo::Pair);
    assert_eq!(resolve_knobs(&knobs, "sm_121").topo, Topo::Pair);
    // The fused consumers ride the same pair bit.
    let sched = pair_sched(Topo::Pair, 4, DType::Bf16, PAIR_MIN_BYTES, 4, 1, false);
    assert_eq!(sched, 4 | SCHED_PAIR);
}
#[test]
fn one_shot_rows_parity() {
    // Any one-shot wire form fits a peer slot payload.
    let c = ONE_SHOT_MAX;
    const _: () = assert!(ONE_SHOT_MAX * 2 <= MAX_BYTES);
    assert!(wire_bytes(c / 4, DType::F32) <= MAX_BYTES);
    // GLM 6144 and Qwen 4096 hidden states, 32 rows.
    for hidden in [4096usize, 6144] {
        for rows in [1usize, 8, 16, 32] {
            let bytes = rows * hidden * 4;
            let (sched, grid) = pick(bytes, bytes, 4, Schedule::Auto, CROSS);
            assert_eq!(intel_sched(true, sched, grid, 4, bytes, c), (4, 1));
        }
    }
    // Cap-edge table: one-shot at the cap, the pick past it.
    for (i, s, g, r, b, cap, want) in [
        (true, 0u32, 1u32, 4u32, c, c, (4u32, 1u32)),
        (true, 2, LARGE_GRID, 4, c + 1, c, (2, LARGE_GRID)),
        (true, 0, 1, 4, 20 << 10, c, (4, 1)),
        (true, 0, 1, 4, 5120, 0, (0, 1)),
        (true, 0, 1, 8, 5120, c, (0, 1)),
        (false, 0, 1, 4, 5120, c, (0, 1)),
        (true, 0, LARGE_GRID, 4, 5120, c, (4, 1)),
        (true, 2, LARGE_GRID, 4, 5120, c, (4, 1)),
        (true, 3, LARGE_GRID, 4, c, c, (4, 1)),
        (true, 2, LARGE_GRID, 8, 1024, c, (2, LARGE_GRID)),
        (false, 2, LARGE_GRID, 4, 1024, c, (2, LARGE_GRID)),
    ] {
        assert_eq!(intel_sched(i, s, g, r, b, cap), want);
    }
    // Over-cap prefill sums keep the schedule `pick` chose.
    let over = c + 4096;
    let wb = wire_bytes(over / 4, DType::Fp8);
    let (sched, grid) = pick(over, wb, 4, Schedule::Auto, CROSS);
    assert_eq!(sched, 2, "the over-cap sum rides butterfly");
    assert_eq!(intel_sched(true, sched, grid, 4, over, c), (sched, grid));
    let (sched, grid) = pick(1 << 20, 1 << 20, 4, Schedule::Auto, CROSS);
    assert_eq!(sched, 3, "huge payloads ride scatter");
    assert_eq!(intel_sched(true, sched, grid, 4, 1 << 20, c), (sched, grid));
    // 4096 bf16 elems and neighbours (16 KiB and below).
    for elems in [4096u32, 6144, 8192] {
        let bytes = elems as usize * 2;
        let wbytes = wire_bytes(elems as usize, DType::Bf16);
        assert!(wbytes <= 16 << 10, "decode payload {elems}");
        // The grid hint stays on large_grid ...
        assert_eq!(sum_grid_hint(4, wbytes, 64, LARGE_GRID), LARGE_GRID);
        // `pick` opens at one CTA and Intel Auto forces one-shot.
        let (sched, grid) = pick(bytes, wbytes, 4, Schedule::Auto, CROSS);
        assert_eq!((sched, grid), (0, 1));
        assert_eq!(intel_sched(true, sched, grid, 4, bytes, c), (4, 1));
        // A single-chunk sum never rebalances.
        let hc = H16_MAX_FLOATS as u32;
        assert_eq!(chunk_step(elems, hc, true), hc);
    }
    // Every one-shot-sized sum lands on one CTA.
    for b in [1024usize, 8192, 384 << 10, c] {
        let (s, g) = pick(b, b, 4, Schedule::Auto, CROSS);
        assert_eq!(intel_sched(true, s, g, 4, b, c), (4, 1));
    }
}
#[test]
fn prefill_grid_chunks() {
    let elems = 16_777_216u32; // 4096 x 4096 bf16
    let bytes = elems as usize * 2;
    let wbytes = wire_bytes(elems as usize, DType::Bf16);
    assert_eq!(wbytes, 32 << 20, "the prefill AR wire");
    // TP4 large payloads reach `collect_grid` like TP3 and TP8.
    let (large, collect) = resolved_grids(&resolve_knobs(&Knobs::default(), "0xe223"), 128);
    assert_eq!(sum_grid_hint(4, wbytes, collect, large), 64);
    assert_eq!(sum_grid_hint(3, wbytes, collect, large), 64);
    assert_eq!(sum_grid_hint(8, wbytes, collect, large), 64);
    // Pairs and sub-megabyte wires keep the small grid.
    assert_eq!(sum_grid_hint(2, wbytes, collect, large), large);
    let sub = COLLECT_GRID_BYTES - 1;
    assert_eq!(sum_grid_hint(4, sub, collect, large), large);
    // Secondary lanes: prefill owns the lane, decode stays capped.
    assert_eq!(lane_clamp(collect, 128, bytes, CROSS[1]), collect);
    assert_eq!(lane_clamp(collect, 128, CROSS[1] - 1, CROSS[1]), 16);
    assert_eq!(lane_clamp(8, 48, CROSS[1] - 1, CROSS[1]), 8);
    assert_eq!(lane_clamp(LARGE_GRID, 24, 16 << 10, CROSS[1]), 4);
    assert_eq!(lane_clamp(LARGE_GRID, 188, 16 << 10, CROSS[1]), 16);
    // End-to-end plan for the prefill AR: scatter, `collect_grid` survives.
    let (sched, grid) = pick(bytes, wbytes, 4, Schedule::Auto, CROSS);
    assert_eq!((sched, grid), (3, LARGE_GRID));
    let hint = sum_grid_hint(4, wbytes, collect, grid);
    assert_eq!(lane_clamp(hint, 128, bytes, CROSS[1]), 64);
    // Balanced chunking: three even 16-aligned chunks.
    let chunk = H16_MAX_FLOATS as u32;
    let step = chunk_step(elems, chunk, true);
    assert_eq!(step, 5_592_416);
    let chunks: Vec<u32> = (0..elems)
        .step_by(step as usize)
        .map(|o| step.min(elems - o))
        .collect();
    assert_eq!(chunks, [5_592_416, 5_592_416, 5_592_384]);
    assert!(chunks.iter().all(|&n| n >= step / 2 && n <= chunk));
    for &n in &chunks {
        assert!(n as usize * 2 + 12 <= MAX_BYTES, "chunk {n} past the slot");
    }
    // The kernel carries the same rule as `chunk_step`.
    for text in [intel_source(), source()] {
        assert!(text.contains("uint nc = total / chunk"));
        assert!(text.contains("& ~15u"));
        assert!(text.contains("off += cstep"));
    }
    // Non-scatter and single-chunk sums keep the untouched stride.
    assert_eq!(chunk_step(elems, chunk, false), chunk);
    assert_eq!(chunk_step(chunk, chunk, true), chunk);
    assert_eq!(chunk_step(chunk + 16, chunk, true), 4_194_304);
    // Residency covers every active peer slot payload.
    let mut knobs = Knobs::default();
    let rlb = plan::RESIDENT_LARGE_BYTES;
    assert_eq!(resolve_knobs(&knobs, "0xe223").resident_large_bytes, rlb);
    assert_eq!(rlb, MAX_BYTES);
    knobs
        .parse("p2p_sum:resident_large_bytes=67108864")
        .unwrap();
    let big = resolve_knobs(&knobs, "0xe223").resident_large_bytes;
    assert_eq!(big, 64 << 20);
    knobs.parse("p2p_sum:resident_large_bytes=0").unwrap();
    let zeroed = resolve_knobs(&knobs, "0xe223").resident_large_bytes;
    assert_eq!(zeroed, 0);
    let ranges = resident_ranges(4, MAX_BYTES, 4096);
    for par in 0..2usize {
        for src in 0..4usize {
            let base = (par * 4 + src) * SLOT_BYTES;
            let hi = base + MAX_BYTES + 4096;
            assert!(ranges.iter().any(|&(a, l)| a <= base && hi <= a + l));
        }
    }
    // The large-sum pass adds the missing 95% of slots.
    let prefix = resident_ranges(4, 2 * ONE_SHOT_MAX, 4096);
    let hi0 = 2 * 4 * SLOT_BYTES + MAX_BYTES;
    let cov = prefix.iter().any(|&(a, l)| a <= hi0 && a + l >= hi0);
    assert!(!cov, "the prefix already covered the slot body");
}
