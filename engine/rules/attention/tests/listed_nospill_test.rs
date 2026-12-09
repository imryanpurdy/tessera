//! Intel Xe2 `.ze_info` zero-spill regression test for `listed_attend`.

#[test]
fn listed_nospill_bmg() {
    tessera_attention::listed_check::assert_bmg_nospill();
}
