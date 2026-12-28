//! Tests for gathers in one flag round, whole and split.

use super::MAX_BYTES;
use super::fused::{DISABLE_HOST_STOP_ENV, P2pKnobs, intel_source, once_source, resolve_knobs};
use super::once::{BULK, Bulk, Even, ONCE, SPLIT, fits, part_of, raw};
use crate::p2p_test::xe2_asm;
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::GatherOp;

fn at(chip: &str) -> P2pKnobs {
    resolve_knobs(&Knobs::default(), chip)
}

#[test]
fn one_round_by_size() {
    let cap = at("0xe223").gather_once_max;
    for (rows, width, want) in [(1, 640, true), (16, 512, true), (16, 513, false)] {
        let part = rows * width;
        assert_eq!(fits(cap, part, (4 * part, rows), true), want);
    }
    for (part, total, rows) in [(0, 64, 1), (64, 256, 0), (65, 256, 4), (256, 64, 1)] {
        assert!(!fits(cap, part, (total, rows), false));
    }
    for chip in ["0xe20b", "sm_121", "gfx942"] {
        let r = at(chip);
        assert_eq!((r.gather_once_max, r.split_gather_rows), (0, 0));
    }
    for (switch, want) in [("GATHER_ONESHOT", (0, 0)), ("SPLIT", (cap, 0))] {
        let name = format!("TESSERA_DISABLE_P2P_{switch}");
        let r = at("0xe223").without(|off| off == name);
        assert_eq!((r.gather_once_max, r.split_gather_rows), want);
    }
}

/// Every rank finds its own columns and one widest share.
#[test]
fn shares_place_parts() {
    let part = |widths: &[usize], rank: u32, part, total| {
        let op = GatherOp {
            from: 0,
            to: 1 << 20,
            part,
            total,
            widths,
            rows: 4,
            wire: DType::Bf16,
            bf16: true,
        };
        part_of(op, (rank, 4)).map(|(op, widest)| (op.my_off, op.part, widest))
    };
    assert_eq!(part(&[640; 4], 1, 2560, 10_240), Some((640, 2560, 2560)));
    let uneven = [16, 32, 8, 8];
    let ends = [(0, 64), (1, 128), (3, 32)].map(|(rank, own)| part(&uneven, rank, own, 256));
    let want = [(0, 64, 128), (16, 128, 128), (56, 32, 128)];
    assert_eq!(ends, want.map(Some));
    // Every share must be there, filled and of one size.
    assert!(part(&[16, 0, 24, 24], 0, 64, 256).is_none());
    assert!(part(&[16; 3], 0, 64, 192).is_none() && part(&[16; 3], 3, 64, 192).is_none());
    assert!(part(&uneven, 0, 128, 256).is_none() && part(&uneven, 0, 64, 512).is_none());
}

/// Gathers that round on the wire keep the old program.
#[test]
fn rounding_wires_decline() {
    let wires = [DType::F32, DType::Bf16, DType::F16, DType::Fp8];
    assert_eq!(wires.map(|w| raw(w, false)), [true, false, false, false]);
    assert_eq!(wires.map(|w| raw(w, true)), [false, true, false, false]);
}

/// Peer stores of `asm`, split at its system release.
fn peer_stores(asm: &str) -> Vec<Vec<&str>> {
    let sides = asm.split("fence.ugm.evict.sysrel");
    let peer = |w: &&str| w.starts_with("store.ugm.") && w.ends_with(".uc.uc");
    sides
        .map(|side| side.split_whitespace().filter(peer).collect())
        .collect()
}

/// Payload and sizes, a release, the flags, then a barrier.
#[test]
fn one_round_fences() {
    let names = [SPLIT[0], ONCE, SPLIT[1]];
    let names = names.as_flattened();
    assert!(names.iter().all(|entry| !intel_source().contains(entry)));
    let text = once_source(false);
    let Some(asm) = xe2_asm(&text, names) else {
        return;
    };
    assert!(asm.iter().all(|a| !a.contains("call")), "a call in a wait");
    let [wide, half, pair] =
        ["d32x4", "d16u32", "d32x2"].map(|w| format!("store.ugm.{w}.a64.uc.uc"));
    let payload: Vec<&str> = [&wide, &wide, &wide, &half, &half, &half, &pair]
        .map(String::as_str)
        .into();
    let sent = [payload, vec![&pair]];
    let none = [Vec::new()];
    for (at, asm) in asm.iter().enumerate() {
        let want = [&sent[..], &sent, &none][at / 2];
        assert_eq!(peer_stores(asm), want, "{}", names[at]);
    }
    // Flags before the payload must not pass.
    let flags = "    publish_tails(areas, seq, me, 4u, true, true, true);\n";
    let payload = "    write_gather_bytes(areas, seq, me, from_ptr, bytes);\n";
    let early = text
        .replace(flags, "")
        .replace(payload, &format!("{flags}{payload}"));
    assert_ne!(peer_stores(&xe2_asm(&early, names).unwrap()[0]), sent);
}

/// The small program for even exchanges, each kernel its text.
fn bulk(shape: &str, off: &str, cores: u32) -> Option<Bulk<String>> {
    let mut knobs = Knobs::default();
    for spec in shape.split_whitespace() {
        knobs.parse(&format!("p2p_sum:{spec}")).unwrap();
    }
    let knobs = resolve_knobs(&knobs, "0xe223").without(|name| name == off);
    let compile = |text: &str, _| Ok::<_, String>(text.into());
    Bulk::open(0, &knobs, (cores, 256, 16), compile).unwrap()
}

/// Only whole words that stay apart take the small program.
#[test]
fn even_parts_fit() {
    let (near, far) = (1 << 20, 1 << 30);
    let sum = |from, to, part| Even::sum(from, to, part).fits(2);
    let rows = |from, to, part| Even::rows(from, to, part, 1).fits(2);
    for (from, to, part) in [(near, far, 16), (near, far, MAX_BYTES - 32)] {
        assert!(sum(from, to, part) && rows(from, to, part));
    }
    let long = [0, 72, MAX_BYTES - 16].map(|part| (near, far, part));
    let loose = [(near + 8, far, 64), (near, far + 2, 64), (far, far, 64)];
    for (from, to, part) in long.into_iter().chain(loose) {
        assert!(!sum(from, to, part) && !rows(from, to, part));
    }
    // Rank 2 may keep its rows in place.
    assert!(rows(far + 128, far, 64) && !rows(far + 64, far, 64));
    assert!(sum(far, far + 256, 64) && !sum(far, far + 192, 64) && sum(far + 64, far, 64));
    let columns = |part, rows| Even::columns(near, far, (part, rows), 2).fits(2);
    // One slot must hold all four parts.
    assert!(columns(2048 * 384, 2048) && columns(2047 * 1024, 2047));
    assert!(!columns(12 * 3, 3) && !columns(2048 * 1024, 2048));
    // A rank reads all four parts and keeps one.
    let own = |from, to| Even::own(from, to, (512 * 384, 512), 2).fits(2);
    let part = 512 * 384 * 2;
    assert!(own(near, far) && own(far, far + 4 * part) && own(far + 4 * part, far));
    assert!(!own(far, far + 4 * part - 16) && !own(far + 2 * part, far));
}

/// Payload, a release, the flags, in either register mode.
#[test]
fn bulk_fences() {
    assert!(bulk("intel_bulk=0", "", 32).is_none());
    assert!(bulk("intel_bulk=2", "TESSERA_DISABLE_P2P_BULK", 32).is_none());
    // Half of a card's threads must hold every group.
    let groups = [32, 6, 0].map(|cores| bulk("intel_bulk=2", "", cores).unwrap().groups);
    assert_eq!(groups, [16, 6, 1]);
    // Each long wait marks a host page with a pair.
    let forms = [
        ("intel_bulk=1", DISABLE_HOST_STOP_ENV, 0, "r127"),
        ("intel_bulk=1", "", 1, "r127"),
        ("intel_bulk=2", "", 1, "r255"),
    ];
    for (form, off, marks, registers) in forms {
        let text = &bulk(form, off, 32).unwrap().kernels[0];
        let Some(asm) = xe2_asm(text, &BULK) else {
            return;
        };
        let marks = vec!["store.ugm.d32x2.a64.uc.uc"; marks];
        for asm in &asm {
            let sent = [&marks[..], &["store.ugm.d32x4.a64.uc.uc"; 3]].concat();
            assert_eq!(peer_stores(asm), [sent, Vec::new(), marks.clone()]);
            let (payload, rest) = asm.split_once("fence.ugm.evict.sysrel").unwrap();
            let flag = "atomic_store.ugm.d64";
            assert!(!payload.contains(flag) && rest.contains(flag));
            assert!(asm.contains(registers) && !asm.contains("call"));
        }
    }
}
