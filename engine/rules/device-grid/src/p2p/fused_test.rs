//! Tests for the fused Intel consumers and residency.

use super::fused::{
    DISABLE_HOST_STOP_ENV, DISABLE_LEAN_SUM_ENV, DISABLE_NEXT_ACKS_ENV, DISABLE_P2P_FAST_ENV,
    DISABLE_P2P_FAST_SYNC_ENV, FUSED_ADD_NORM, FUSED_HC_POST, HC_POST_BF16_ENTRY, HC_POST_ENTRY,
    LAST_ACKS, ONE_SHOT_MAX, SCHED_FAST_OS, SCHED_FAST_SYNC, SCHED_LEAN_SUM, SUM_NORM_BF16_ENTRY,
    SUM_NORM_ENTRY, VERIFY_ONE_SHOT_MAX, ack_offset, area_bytes, fast_sched, fast_sync_sched,
    fused_by_wire, hc_post_fusable, intel_defines, intel_sched, intel_source, last_acks_source,
    lean_sched, lean_sum_from, norm_flags, once_source, report_fused, report_path,
    resident_payload, resident_ranges, source, sum_plan, touched_ranges,
};
use super::once::{ONCE, SPLIT};
use super::wide::ENTRIES as WIDE;
use super::{BF16_ENTRY, GATHER_ROWS_BF16_ENTRY, RS_BF16_ENTRY, most_groups};
use super::{LARGE_GRID, MAX_BYTES, Schedule, pick, resolve_knobs, resolved_grids};
use crate::p2p_test::xe2_asm;
use tessera_gpukit::backend::Backend as Gpu;
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::HcPostSum;

fn args(hidden: usize) -> HcPostSum {
    HcPostSum {
        from: 1,
        hyper: 2,
        inj: 3,
        out: 4,
        rows: 2,
        hc: 4,
        hidden,
        flags: 0,
        wire: DType::F32,
        io_bf16: false,
    }
}

#[test]
fn intel_only_entries() {
    let (i, c) = (intel_source(), source());
    let all = [
        SUM_NORM_ENTRY,
        SUM_NORM_BF16_ENTRY,
        HC_POST_ENTRY,
        HC_POST_BF16_ENTRY,
    ];
    for e in all {
        assert!(i.contains(e) && !c.contains(e));
    }
    assert!(i.contains("#ifdef P2P_INTEL") && !i.contains("add4(r, r * wv)"));
    assert!(i.contains("plus_one ? (r + r * wv) : (r * wv)"));
    let (r, w) = (f32::from_bits(0x3f00_8001), -0.99609375f32);
    let bf = |x: f32| ((x.to_bits() + 0x7fff + ((x.to_bits() >> 16) & 1)) >> 16) as u16;
    assert_eq!(bf(r.mul_add(w, r)), 0x3b01);
    assert_eq!(bf(r + std::hint::black_box(r * w)), 0x3b00);
}

#[test]
fn wire_picks_the_kernel() {
    let both = (Some("sum_norm"), Some("sum_norm_bf16"));
    for (w, want) in [
        (DType::F32, Some(&"sum_norm")),
        (DType::Bf16, Some(&"sum_norm_bf16")),
        (DType::F16, None),
        (DType::Fp8, None),
    ] {
        assert_eq!(fused_by_wire(&both.0, &both.1, w), want);
    }
    let (m, h) = (None, Some("hc_post_bf16"));
    assert_eq!(fused_by_wire(&m, &h, DType::F32), None);
    assert_eq!(fused_by_wire(&m, &h, DType::Bf16), Some(&"hc_post_bf16"));
    (0..4u32).for_each(|b| assert_eq!(norm_flags(b & 1 != 0, b & 2 != 0), b));
}

#[test]
fn hc_post_vec4_gate() {
    assert!(hc_post_fusable(&args(6144)) && hc_post_fusable(&args(4)));
    for w in [6143, 1, 0, usize::MAX] {
        assert!(!hc_post_fusable(&args(w)));
    }
    let bad = |f: fn(&mut HcPostSum)| {
        let mut a = args(6144);
        f(&mut a);
        assert!(!hc_post_fusable(&a));
    };
    bad(|a| a.rows = 0);
    bad(|a| a.hc = 0);
    bad(|a| a.wire = DType::F16);
    bad(|a| (a.rows, a.hidden) = (1 << 21, 4096));
    assert!(hc_post_fusable(&args(4096)));
}

#[test]
fn resident_ranges_align() {
    let (nr, area, payload) = (4u32, area_bytes(4), resident_payload(ONE_SHOT_MAX));
    let touched = touched_ranges(nr, payload);
    let touched_bytes: usize = touched.iter().map(|&(_, l)| l).sum();
    let page4k = resident_ranges(nr, payload, 4096);
    assert_eq!(page4k.iter().map(|&(_, l)| l).sum::<usize>(), touched_bytes);
    let ack = ack_offset(nr);
    for page in [4 * 1024, 64 * 1024, 2 * 1024 * 1024] {
        let ranges = resident_ranges(nr, payload, page);
        assert!(!ranges.is_empty());
        assert!(ranges.windows(2).all(|p| p[0].0 + p[0].1 < p[1].0));
        for &(off, len) in &ranges {
            assert_eq!((off % page, len % page), (0, 0));
            assert!(off + len <= area.next_multiple_of(page));
        }
        for &(off, len) in &touched {
            assert!(ranges.iter().any(|&(a, l)| a <= off && off + len <= a + l));
        }
        let whole = resident_ranges(nr, MAX_BYTES, page);
        assert!(whole.len() < touched.len());
        assert!(whole.iter().any(|&(a, l)| a <= ack && ack + 4096 <= a + l));
    }
    assert_eq!(resident_payload(ONE_SHOT_MAX), 2 * ONE_SHOT_MAX);
    assert_eq!(resident_payload(ONE_SHOT_MAX * 2), 4 * ONE_SHOT_MAX);
}

#[test]
fn one_shot_select() {
    let (c, d) = (ONE_SHOT_MAX, Knobs::default());
    for (a, s, g, r, b, cap, want) in [
        (true, 0, 1, 4, c, c, (4, 1)),
        (true, 0, 1, 4, c + 1, c, (2, 1)),
        (true, 0, 1, 4, 5120, 0, (2, 1)),
        (true, 0, LARGE_GRID, 4, 5120, c, (4, 1)),
        (true, 2, 1, 4, 5120, c, (4, 1)),
        (true, 2, 1, 4, c + 1, c, (2, 1)),
        (true, 0, 1, 8, 5120, c, (2, 1)),
        (false, 0, 1, 4, 5120, c, (0, 1)),
    ] {
        assert_eq!(intel_sched(a, s, g, r, b, cap), want);
    }
    assert_eq!(resolve_knobs(&d, "sm_121").one_shot_max, c);
    assert_eq!(
        resolve_knobs(&d, "0xe223").one_shot_max,
        VERIFY_ONE_SHOT_MAX
    );
    let mut k = Knobs::default();
    k.parse("p2p_sum:one_shot_max_bytes=16384").unwrap();
    assert_eq!(resolve_knobs(&k, "0xe223").one_shot_max, c);
}

#[test]
fn fast_oneshot_audit() {
    let p = |k: &Knobs, chip, b, l, f, s| {
        let r = resolve_knobs(k, chip);
        let (sc, g) = pick(b, b, 4, Schedule::Auto, r.cross);
        let (sc, g) = intel_sched(true, sc, g, 4, b, r.one_shot_max);
        let g = [g, resolved_grids(&r, 32).0][usize::from(g > 1)];
        let sc = lean_sched(sc, g, r.lean_sum && l);
        let sc = fast_sched(sc, g, 4, r.p2p_fast && f);
        (fast_sync_sched(sc, g, 4, r.p2p_fast_sync && s), g)
    };
    let (k, lean, f0) = (Knobs::default(), 4 | SCHED_LEAN_SUM, 4 | SCHED_FAST_OS);
    let (fast, b70) = (lean | SCHED_FAST_OS, resolve_knobs(&k, "0xe223"));
    let sync = fast | SCHED_FAST_SYNC;
    assert!(b70.lean_sum && b70.p2p_fast && b70.p2p_fast_sync && b70.hc_post_sum);
    for chip in ["0xe20b", "sm_121", "sm_120", "gfx942"] {
        let r = resolve_knobs(&k, chip);
        assert!(!r.lean_sum && !r.p2p_fast && !r.p2p_fast_sync && r.hc_post_sum);
    }
    for b in [5120, 16384, 20480, 40960, 81920] {
        assert_eq!(p(&k, "0xe223", b, true, true, true), (sync, 1));
        assert_eq!(p(&k, "0xe223", b, true, true, false), (fast, 1));
        assert_eq!(p(&k, "0xe223", b, true, false, true), (lean, 1));
        assert_eq!(p(&k, "0xe223", b, false, true, true), (f0, 1));
        let g = [1, LARGE_GRID][usize::from(b >= 24 << 10)];
        let want = [(2, g), (4, 1)][usize::from(b <= ONE_SHOT_MAX)];
        assert_eq!(p(&k, "0xe20b", b, true, true, true), want);
        let sp = sum_plan(&k, "0xe223", Gpu::Intel, 4, b / 2, DType::Bf16, true);
        assert_eq!(sp, (4, 1));
    }
    for (s, g, r) in [(4, 2, 4), (4, 1, 2), (2, 1, 4)] {
        assert_eq!(fast_sched(s, g, r, true), s);
    }
    for (s, g, r) in [(lean, 1, 4), (f0, 1, 4), (fast, 2, 4), (fast, 1, 2)] {
        assert_eq!(fast_sync_sched(s, g, r, true), s);
    }
    let mut ov = Knobs::default();
    for s in "intel_lean_sum=0 intel_p2p_fast=0 intel_p2p_fast_sync=0".split(' ') {
        ov.parse(&format!("p2p_sum:{s}")).unwrap();
    }
    let r = resolve_knobs(&ov, "0xe223");
    assert!(!r.lean_sum && !r.p2p_fast && !r.p2p_fast_sync && r.hc_post_sum);
    assert_eq!(DISABLE_LEAN_SUM_ENV, "TESSERA_DISABLE_P2P_LEAN_FENCE");
    assert_eq!(DISABLE_P2P_FAST_ENV, "TESSERA_DISABLE_P2P_FAST");
    assert_eq!(DISABLE_P2P_FAST_SYNC_ENV, "TESSERA_DISABLE_P2P_FAST_SYNC");
    for v in [None, Some(""), Some("0"), Some("false"), Some("off")] {
        assert!(lean_sum_from(v));
    }
    for v in ["1", "true", "TRUE", "on", " yes "] {
        assert!(!lean_sum_from(Some(v)));
    }
    for n in [5usize, 13, 19, 35, 67] {
        let (hi, p1) = (n / 4, (n / 4) & !1);
        let mut got: Vec<_> = (0..(p1 >> 1)).flat_map(|q| [q * 2, q * 2 + 1]).collect();
        got.extend(p1..hi);
        assert_eq!(got, (0..hi).collect::<Vec<_>>());
    }
    for h in [0x0000u16, 0x8000, 0x0001, 0x3f80, 0x7f7f, 0x7f80, 0xff80] {
        let b = u32::from(h) << 16;
        assert_eq!((b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16, h);
    }
}

#[test]
fn report_codes_distinct() {
    let (mut all, b, rn, rh) = (0u64, DType::Bf16, FUSED_ADD_NORM, FUSED_HC_POST);
    for once in [true, false] {
        for io in [false, true] {
            for w in [DType::F32, b, DType::F16, DType::Fp8] {
                for s in 0..=4u32 {
                    assert_eq!(report_path(&mut all, 0, s, io, w, 1, 64), once);
                }
                for f in [rn, rh] {
                    assert_eq!(report_fused(&mut all, 0, f, io, w, 64), once);
                }
            }
        }
    }
    assert_eq!(all.count_ones(), 56);
}

#[test]
fn p2p_bounds_before_use() {
    let c = source();
    let def = c.find("#define P2P_BOUNDS").expect("P2P_BOUNDS defined");
    let first = c.find("P2P_BOUNDS void").expect("P2P_BOUNDS used");
    assert!(
        def < first,
        "P2P_BOUNDS used before its #define in the CUDA P2P source"
    );
}

#[test]
fn ce_drains_every_hit() {
    let mut drains = 0;
    for (hit, expected) in [(true, 1), (true, 2), (false, 2), (true, 3)] {
        let result = super::fused::finish_ce(hit, || {
            drains += 1;
            Ok(())
        });
        assert_eq!(result.unwrap(), hit);
        assert_eq!(drains, expected);
    }
}

/// The defines of a chip whose host ends long waits.
fn stop_defines() -> String {
    let on = resolve_knobs(&Knobs::default(), "0xe223");
    let defines = intel_defines(&on);
    let off = on.without(|name| name == DISABLE_HOST_STOP_ENV);
    assert!(!defines.is_empty() && intel_defines(&off).is_empty());
    defines
}

/// Host stops keep every fence, barrier and wide access.
fn keep_fences(text: &str, names: &[&str], changed: &[usize]) {
    // A compile takes seconds, so both run together.
    let asm = std::thread::scope(|scope| {
        let start = |d: String| scope.spawn(move || xe2_asm(&(d + text), names));
        [String::new(), stop_defines()]
            .map(start)
            .map(|job| job.join().unwrap())
    });
    let [Some(old), Some(new)] = asm else {
        return;
    };
    for (old, new) in changed.iter().map(|&k| (&old[k], &new[k])) {
        let count = |op: &str| [old, new].map(|asm| asm.matches(op).count());
        let [before, after] = count("call");
        assert!(old != new && after <= before);
        for op in [
            "fence.",
            "send.gtwy",
            "load.ugm.d32x4.a64.uc.uc",
            "store.ugm.d32x4.a64.uc.uc",
        ] {
            let [before, after] = count(op);
            assert_eq!(after, before, "{op}");
        }
    }
}

/// Half of a card's threads must hold every group.
#[test]
fn groups_need_room() {
    assert_eq!([32, 1024].map(|lanes| most_groups(32, lanes)), [512, 16]);
    let most = [0, 20, 32].map(|cores| most_groups(cores, 256));
    assert_eq!(most, [0, 40, 64]);
}

#[test]
fn sums_keep_fences() {
    let names = [
        BF16_ENTRY,
        GATHER_ROWS_BF16_ENTRY,
        RS_BF16_ENTRY,
        SUM_NORM_BF16_ENTRY,
    ];
    keep_fences(&intel_source(), &names, &[0, 1, 3]);
}

#[test]
fn gathers_keep_fences() {
    let names = [ONCE[0], ONCE[1], SPLIT[1][1]];
    keep_fences(&once_source(false), &names, &[0, 1, 2]);
}

/// Parts, one release, then flags that free older parts.
#[test]
fn next_acks_fences() {
    let at = |spec: &str| {
        let mut knobs = Knobs::default();
        knobs.parse(&format!("p2p_sum:{spec}")).unwrap();
        resolve_knobs(&knobs, "0xe223")
    };
    let served = resolve_knobs(&Knobs::default(), "0xe223");
    assert_eq!((served.next_acks, served.halves), (64, 28));
    assert_eq!(at("intel_next_acks=0").next_acks, 0);
    assert_eq!(at("intel_next_acks_rows=8").next_acks, 8);
    // The copy engine knows only acks that end a launch.
    assert!(!at("p2p_ce=1").owes_acks());
    let text = intel_defines(&served) + &once_source(true) + tessera_intel_grid::WIDE;
    let killed = served.without(|name| name == DISABLE_NEXT_ACKS_ENV);
    assert_eq!(killed.next_acks, 0);
    let Some(asm) = xe2_asm(&text, &WIDE) else {
        return;
    };
    let ops = ["store.ugm.d32x4.a64.uc.uc", "store.ugm.d32x2.a64.uc.uc"];
    for asm in &asm {
        let (before, behind) = asm.split_once("fence.ugm.evict.sysrel").unwrap();
        let count = |side: &str| ops.map(|op| side.matches(op).count());
        // Sums read four words ahead. Then come flags and marks.
        assert_eq!([count(before), count(behind)], [[15, 0], [0, 2]]);
        // One frees the peers' parts, one turns the pass.
        assert_eq!(behind.matches("atomic_store.ugm.d64").count(), 2);
        assert_eq!(behind.matches("fence.ugm").count(), 2);
        assert!(!behind.contains("fence.ugm.invalidate.gpu"));
        // Every fence that lets parts out precedes every flag.
        let (_, flags) = behind.rsplit_once("fence.ugm.evict.sysrel").unwrap();
        assert_eq!(count(flags), [0, 2]);
    }
    // The last acks are one store a peer.
    let last = xe2_asm(&last_acks_source(), &[LAST_ACKS]).unwrap();
    assert_eq!(last[0].matches("store.ugm.").count(), 3);
    assert_eq!(last[0].matches("atomic_store.ugm.d64").count(), 3);
}
