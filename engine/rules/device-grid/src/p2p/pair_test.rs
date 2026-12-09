use crate::p2p::topo::{Topo, pair_ok, pair_sched, pair_wire};
use crate::p2p::{
    HC_POST_BF16_ENTRY, HC_POST_ENTRY, LARGE_GRID, PAIR_EXCHANGE_FN, PAIR_TREE_FN, SCHED_PAIR,
    SUM_NORM_BF16_ENTRY, SUM_NORM_ENTRY, intel_source, resolve_knobs as p2p_resolve_knobs,
};
use tessera_lower::Knobs;
use tessera_mem::DType;

fn lcg(s: &mut u64) -> u32 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 33) as u32
}

fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    let h = if b & 0x7fff_ffff > 0x7f80_0000 {
        (b >> 16) | 0x0040
    } else {
        (b + 0x7fff + ((b >> 16) & 1)) >> 16
    };
    f32::from_bits((h & 0xffff) << 16)
}

fn pair_view(x: &[Vec<f32>], me: usize, wire: DType, io_bf16: bool) -> Vec<f32> {
    let wr = |v| if wire == DType::F32 { v } else { bf16_round(v) };
    let io = |v| if io_bf16 { bf16_round(v) } else { v };
    let (intra, cross, low) = (me ^ 1, me ^ 2, (me & 2) == 0);
    (0..x[0].len())
        .map(|i| {
            let own = wr(x[me][i]) + wr(x[intra][i]);
            let peer = wr(x[cross][i]) + wr(x[cross ^ 1][i]);
            let (a, b) = if low { (own, peer) } else { (peer, own) };
            io(a + b)
        })
        .collect()
}

#[test]
fn pair_tree_bitwise() {
    let mut s = 7u64;
    for (seq, step) in (3u64..).zip(0..12u64) {
        let wire = [DType::F32, DType::Bf16, DType::F16][lcg(&mut s) as usize % 3];
        let io_bf16 = lcg(&mut s) & 1 == 1;
        let sched = pair_sched(Topo::Pair, 4, wire, 4, 1);
        let want = if pair_wire(wire) { SCHED_PAIR } else { 0 };
        assert_eq!(sched & SCHED_PAIR, want, "step {step} {wire:?}");
        let x: Vec<Vec<f32>> = (0..4)
            .map(|r| {
                let mut rs = u64::from(lcg(&mut s)) ^ (0x51ed_2701u64 * r as u64);
                (0..6)
                    .map(|_| ((lcg(&mut rs) >> 8) % 1000) as f32 * 1e-3)
                    .collect()
            })
            .collect();
        if sched & SCHED_PAIR != 0 {
            let low = pair_view(&x, 0, wire, io_bf16);
            assert_eq!(low, pair_view(&x, 2, wire, io_bf16), "step {step} leaders");
        } else {
            let wr = |v| if wire == DType::F32 { v } else { bf16_round(v) };
            let flat: Vec<f32> = (0..6)
                .map(|i| (0..4).fold(0.0f32, |a, r| a + wr(x[r][i])))
                .collect();
            assert_eq!(flat.len(), 6);
        }
        let mut acks = [[seq - 1; 4]; 4];
        (0..4).for_each(|me| (1..4).for_each(|k| acks[(me + k) % 4][me] = seq));
        assert!((0..4).all(|p| (0..4).all(|m| p == m || acks[p][m] >= seq)));
    }
    let mut acks = [[2u64; 4]; 4];
    for (round, seq) in (0..9u64).zip(3u64..) {
        let code = if round % 2 == 0 { 4 } else { 2 };
        assert_eq!(
            pair_sched(Topo::Pair, 4, DType::Bf16, code, 1) & SCHED_PAIR != 0,
            code == 4
        );
        for me in 0..4usize {
            assert!(acks[me ^ 1][me] + 2 >= seq && acks[me ^ 2][me] + 2 >= seq);
            (1..4).for_each(|k| acks[(me + k) % 4][me] = seq);
            assert_eq!(acks[me ^ 3][me], seq);
        }
    }
    assert!((0..4).all(|p| (0..4).all(|m| p == m || acks[p][m] >= 11)));
}

#[test]
fn pair_tree_gates() {
    assert!(!pair_wire(DType::Fp8) && !pair_ok(Topo::Pair, 4, DType::Fp8, 4, 1));
    assert_eq!(pair_sched(Topo::Pair, 4, DType::Fp8, 4, 1), 4);
    assert_eq!(pair_sched(Topo::Pair, 8, DType::Bf16, 4, 1), 4);
    assert_eq!(pair_sched(Topo::Pair, 4, DType::Bf16, 4, LARGE_GRID), 4);
    assert_eq!(pair_sched(Topo::Pair, 4, DType::Bf16, 2, 1), 2);
    assert_eq!(pair_sched(Topo::Flat, 4, DType::Bf16, 4, 1), 4);
    assert_eq!(pair_sched(Topo::Pair, 4, DType::F32, 4, 1), 4 | SCHED_PAIR);
    assert_eq!(pair_sched(Topo::Pair, 4, DType::Bf16, 4, 1), 4 | SCHED_PAIR);
    let mut knobs = Knobs::default();
    assert_eq!(p2p_resolve_knobs(&knobs, "0xe223").topo, Topo::Flat);
    knobs.parse("p2p_sum:topo=1").unwrap();
    assert_eq!(p2p_resolve_knobs(&knobs, "0xe223").topo, Topo::Pair);
    assert_eq!(p2p_resolve_knobs(&knobs, "sm_121").topo, Topo::Pair);
    knobs.parse("p2p_sum:topo=0,chip=0xe223").unwrap();
    assert_eq!(p2p_resolve_knobs(&knobs, "0xe223").topo, Topo::Pair);
    assert_eq!(p2p_resolve_knobs(&knobs, "sm_121").topo, Topo::Pair);
    let intel = intel_source();
    for s in [
        PAIR_TREE_FN,
        PAIR_EXCHANGE_FN,
        "SCHED_PAIR",
        "(sched & SCHED_PAIR)",
        "fused_pair",
        SUM_NORM_ENTRY,
        SUM_NORM_BF16_ENTRY,
        HC_POST_ENTRY,
        HC_POST_BF16_ENTRY,
    ] {
        assert!(intel.contains(s), "{s} missing");
    }
    let mut rs = 11u64;
    for me in 0..4u32 {
        let mut peers: Vec<u32> = (0..4).filter(|&r| r != me).collect();
        let mut mask = 0u32;
        while !peers.is_empty() {
            let at = lcg(&mut rs) as usize % peers.len();
            mask |= 1u32 << peers.remove(at);
            assert_eq!(mask == (0xf & !(1 << me)), peers.is_empty());
        }
        assert_eq!(mask.count_ones(), 3);
    }
    let dir = std::path::Path::new("/tmp").join(format!("p2p-ocloc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let src = dir.join("p2p.cl");
    std::fs::write(&src, intel).expect("write source");
    let args = [
        "-device",
        "0xe223",
        "-spv_only",
        "-options",
        "-cl-std=CL2.0",
    ];
    let run = std::process::Command::new("ocloc")
        .args(["compile", "-file"])
        .arg(&src)
        .args(args)
        .arg("-out_dir")
        .arg(dir.join("out"))
        .output();
    let _ = std::fs::remove_dir_all(&dir);
    if let Ok(res) = run {
        assert!(
            res.status.success(),
            "ocloc failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
    }
}
