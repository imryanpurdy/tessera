use super::memory::Memory;

/// Region copies reach 4 GiB into a known buffer.
#[test]
fn far_places_are_known() {
    let mut memory = Memory::default();
    let (at, far) = (0x7000_0000, 1 << 32);
    memory.add(at, 10 << 30);
    for (place, near) in [(0, true), (far - 64, true), (far - 63, false)] {
        assert_eq!(memory.near(at + place, 64), near);
    }
    assert!(!memory.near(at + far, 64) && !memory.near(at + (9 << 30), 64));
    // Another card's memory is unknown, as are freed bytes.
    assert!(!memory.near(at - 64, 64) && !memory.near(at + (10 << 30) - 4, 8));
    memory.remove(at);
    assert!(!memory.near(at, 64));
    // This one ends at 2^64.
    memory.add(!0 << 23, 1 << 23);
    assert!(memory.near(!63, 64) && memory.near(!0 << 23, 1 << 23) && !memory.near(!63, 65));
}
