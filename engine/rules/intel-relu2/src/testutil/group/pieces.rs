//! The list `intel_mxfp4_group` writes for whole prompt pieces.

use super::{
    CardIn, CardReq, DType, GROUP_ENTRY, Plan, floats_bytes, gen_ids, group_bm, group_card_plan,
    pack_mx4_fast, ref_group, step_readable, u32_bytes, verify_meta,
};

/// Rows of prompt pieces, up to the longest.
const ROWS: [usize; 4] = [65, 512, 2048, 4096];
const EXPERTS: usize = 512;
/// Experts a row picks.
const PICKS: usize = 10;

/// A plan whose first step groups the picks of `rows`.
fn piece_plan(rows: usize) -> Plan {
    let plan = group_card_plan(true, rows, false);
    assert_eq!(plan.steps[0].kernel.name(), GROUP_ENTRY, "{rows} rows");
    assert!(step_readable(&plan, 0), "{rows} rows");
    plan
}

/// Checks that each piece takes the kernel and its list.
pub fn plans() {
    for rows in ROWS {
        piece_plan(rows);
    }
}

/// Picks of all experts, or every third on two.
fn picks(rows: usize, crowded: bool) -> Vec<u32> {
    let mut ids = gen_ids(rows * PICKS, EXPERTS, 0, 5, 0x9e1 + rows as u64);
    if crowded {
        for (i, id) in ids.iter_mut().enumerate().step_by(3) {
            *id = if i % 2 == 0 { 7 } else { 508 };
        }
    }
    ids
}

/// Compares every word of the list with the host version.
pub fn parity(exec: fn(CardReq<'_>) -> (Vec<u8>, f64)) {
    let w_bytes = pack_mx4_fast(EXPERTS, 1024, 768, 0x51a0);
    for rows in ROWS {
        let xb = floats_bytes(&vec![0.125; rows * 768], true);
        for crowded in [false, true] {
            let ids = picks(rows, crowded);
            let ib = u32_bytes(&ids);
            let plan = piece_plan(rows);
            let (bm, read_slot) = (group_bm(&plan), plan.steps[0].write);
            let (raw, us) = exec(CardReq {
                plan,
                w_bytes: &w_bytes,
                inputs: vec![
                    CardIn::new(vec![rows, 768], DType::Bf16, &xb),
                    CardIn::new(vec![rows, PICKS], DType::U32, &ib),
                ],
                step_idx: 0,
                read_slot,
            });
            let words = raw.as_chunks::<4>().0.iter();
            let words: Vec<u32> = words.map(|&b| u32::from_le_bytes(b)).collect();
            let want = ref_group(&ids, EXPERTS, 0, bm);
            verify_meta(&words, &want, bm, ids.len())
                .unwrap_or_else(|e| panic!("{rows} rows, crowded {crowded}: {e}"));
            let tiles = want.tile_count;
            println!("{rows} rows, crowded {crowded}: {tiles} tiles equal, {us:.1} us a launch");
        }
    }
}
