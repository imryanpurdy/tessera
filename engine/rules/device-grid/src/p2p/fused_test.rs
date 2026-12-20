//! Tests for the fused Intel consumers and residency.

use super::fused::{
    DISABLE_LEAN_SUM_ENV, HC_POST_BF16_ENTRY, HC_POST_ENTRY, ONE_SHOT_MAX, SCHED_LEAN_SUM,
    SUM_NORM_BF16_ENTRY, SUM_NORM_ENTRY, VERIFY_ONE_SHOT_MAX, ack_offset, area_bytes,
    fused_by_wire, hc_post_fusable, intel_sched, intel_source, lean_sched, lean_sum_from,
    norm_flags, resident_payload, resident_ranges, source, touched_ranges,
};
use super::{LARGE_GRID, MAX_BYTES, Schedule, pick, resolve_knobs};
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
    let (intel, cu) = (intel_source(), source());
    let entries = [
        SUM_NORM_ENTRY,
        SUM_NORM_BF16_ENTRY,
        HC_POST_ENTRY,
        HC_POST_BF16_ENTRY,
    ];
    for e in entries {
        assert!(intel.contains(e) && !cu.contains(e), "{e}");
    }
    assert!(intel.contains("#ifdef P2P_INTEL") && !intel.contains("add4(r, r * wv)"));
    assert!(intel.contains("plus_one ? (r + r * wv) : (r * wv)"));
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
    let (miss, hit) = (None, Some("hc_post_bf16"));
    assert_eq!(fused_by_wire(&miss, &hit, DType::F32), None);
    assert_eq!(
        fused_by_wire(&miss, &hit, DType::Bf16),
        Some(&"hc_post_bf16")
    );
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
    bad(|a| {
        a.rows = 1 << 21;
        a.hidden = 4096;
    });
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
fn lean_plan_audit() {
    let lp = |k: &Knobs, chip, b| {
        let r = resolve_knobs(k, chip);
        let (s, g) = pick(b, b, 4, Schedule::Auto, r.cross);
        let (s, g) = intel_sched(true, s, g, 4, b, r.one_shot_max);
        (r.lean_sum, lean_sched(s, g, r.lean_sum), g)
    };
    let k = Knobs::default();
    assert_eq!(lp(&k, "0xe223", 5120), (true, 4 | SCHED_LEAN_SUM, 1));
    for chip in ["sm_121", "sm_120", "gfx942", "0xe20b"] {
        let (on, s, _) = lp(&k, chip, 5120);
        assert!(!on && s & SCHED_LEAN_SUM == 0, "{chip}");
    }
    let mut off = Knobs::default();
    off.parse("p2p_sum:intel_lean_sum=0").unwrap();
    let (on, s, _) = lp(&off, "0xe223", 5120);
    assert!(!on && s & SCHED_LEAN_SUM == 0);
    for rows in 1..=16usize {
        assert_eq!(lp(&k, "0xe223", rows * 5120), (true, 4 | SCHED_LEAN_SUM, 1));
    }
    assert_eq!(DISABLE_LEAN_SUM_ENV, "TESSERA_DISABLE_P2P_LEAN_FENCE");
    for raw in [None, Some(""), Some("0"), Some("false"), Some("off")] {
        assert!(lean_sum_from(raw));
    }
    for raw in ["1", "true", "TRUE", "on", " yes "] {
        assert!(!lean_sum_from(Some(raw)));
    }
}
