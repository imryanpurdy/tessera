use super::*;
use crate::p2p::fused::resolve_knobs;
use crate::p2p_test::xe2_asm;

/// Each kernel is its entry's name and its whole text.
fn opened(specs: &str, off: bool, cores: u32) -> Option<Wide<(&'static str, String)>> {
    let mut knobs = tessera_lower::Knobs::default();
    for spec in specs.split_whitespace() {
        knobs.parse(&format!("p2p_sum:{spec}")).unwrap();
    }
    let knobs = resolve_knobs(&knobs, "0xe223").without(|_| off);
    let compile = |text: &str, entry| Ok::<_, String>((entry, text.to_string()));
    Wide::open(0, &knobs, cores, compile)
}

/// A sum with one norm and `more` other values.
fn args(rows: usize, more: usize) -> WideSum {
    WideSum {
        from: 64,
        reads: [64, 64, 64, 0, 0, 64, 64],
        outs: [0, 64, 64],
        rows,
        streams: 3,
        width: 3072,
        more,
        more_out: if more > 0 { 64 } else { 0 },
        floats: [0.0; 4],
    }
}

/// Only the served shape joins, and acks follow the count.
#[test]
fn wide_gates() {
    let on = "intel_next_acks=0 intel_halves_rows=0";
    assert!(opened("intel_fuse_wide=0", false, 32).is_none() && opened(on, true, 32).is_none());
    // The copy engine keeps the sums it moves.
    assert!(opened("p2p_ce=1", false, 32).is_none());
    // Twenty cores surely run 40 of these groups at once.
    let small = opened(on, false, 20).unwrap();
    assert!(small.takes(&args(40, 0)).is_some() && small.takes(&args(41, 0)).is_none());
    let w = opened(on, false, 32).unwrap();
    let place = |a: &WideSum| {
        let (two, form) = w.takes(a)?;
        Some((two, form.kernels[two].0 == ENTRIES[two]))
    };
    let mut two = args(4, 768);
    two.outs[0] = 64;
    assert_eq!(place(&two), Some((1, true)));
    // Longer sums reach the same byte cap at fewer rows.
    let joins = |&(rows, more): &(usize, usize)| place(&args(rows, more)) == Some((0, true));
    assert!([(1, 0), (16, 0), (64, 0)].iter().all(joins));
    assert!([(1, 768), (64, 768), (60, 1024)].iter().all(joins));
    assert!(![(65, 0), (61, 1024), (4, 1028), (4, 766)].iter().any(joins));
    let lower = opened("one_shot_max_bytes=393216", false, 32).unwrap();
    assert!(lower.takes(&args(51, 768)).is_some() && lower.takes(&args(52, 768)).is_none());
    let bad = |f: fn(&mut WideSum)| {
        let mut a = args(4, 768);
        f(&mut a);
        place(&a).is_none()
    };
    assert!(bad(|a| a.rows = 0) && bad(|a| a.width = 2560));
    assert!(bad(|a| a.streams = 4) && bad(|a| a.more_out = 68));
    // Senders of four words would leave half of these behind.
    let next = opened("intel_halves_rows=0", false, 32).unwrap();
    let joins = |rows, more| next.takes(&args(rows, more)).is_some();
    assert!(joins(1, 768) && joins(2, 4) && !joins(1, 4));
    assert!(next.forms.len() == 1 && next.forms[0].kernels[0].1.contains("P2P_NEXT_ACKS 1"));
    // Above its limit a sum acks at its end.
    let few = "intel_next_acks_rows=8";
    let both = opened(&format!("{few} intel_halves_rows=0"), false, 32).unwrap();
    let way = |w: &Wide<_>, rows, more| w.takes(&args(rows, more)).unwrap().1.way;
    let later = |rows| way(&both, rows, 768) == Way::Next;
    assert_eq!([1, 8, 9, 51].map(later), [true, true, false, false]);
    assert!(!both.forms[1].kernels[0].1.contains("P2P_NEXT_ACKS 1"));
    // From its own limit on, a sum crosses in halves.
    let all = opened(&format!("{few} intel_halves_rows=24"), false, 32).unwrap();
    let ways = [8, 9, 23, 24, 51].map(|rows| way(&all, rows, 768));
    let [next, end, halves] = [Way::Next, Way::End, Way::Halves];
    assert_eq!(ways, [next, end, end, halves, halves]);
    // By default sums do not ack at their end.
    let served = opened("", false, 32).unwrap();
    let ways = [1, 27, 28, 64].map(|rows| way(&served, rows, 768));
    assert_eq!(ways, [next, next, halves, halves]);
    // Parts of a cache line would cross slowly.
    assert_eq!(
        [0, 128, 64].map(|more| way(&all, 24, more)),
        [halves, halves, end]
    );
    let texts = all
        .forms
        .iter()
        .map(|f| f.kernels[0].1.contains("P2P_HALVES 1\n"));
    assert!(texts.eq([true, false, false]));
    let one = &w.forms[0].kernels[0].1;
    // A group must not wait for one that comes later.
    assert!(!tessera_intel_grid::WIDE.contains("is_leader_block"));
    // Whole vec4s leave the sender's leader block without a tail.
    assert!(one.contains("src, vec4s * 4u, 0u, vec4s);"));
    let acks = ["last_cta(cnt", "barrier(CLK_GLOBAL", "publish_acks("];
    assert!(acks.map(|call| one.rfind(call).unwrap()).is_sorted());
    // Bits match the separate step only without contraction.
    assert!(one.contains("#pragma OPENCL FP_CONTRACT OFF"));
    let asm = xe2_asm(one, &ENTRIES);
    assert!(asm.is_none_or(|both| both.iter().all(|a| a.contains("math.exp"))));
    let asm = xe2_asm(&all.forms[0].kernels[0].1, &ENTRIES);
    assert!(asm.is_none_or(|both| both.iter().all(|a| a.contains("math.exp"))));
}
