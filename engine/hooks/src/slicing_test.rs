use crate::Slicing;

#[test]
fn slices_by_time() {
    let count = Slicing::default();
    let cut = |rows| count.slices(rows, 225_000);
    assert_eq!([64, 127, 128, 383, 384, 4096].map(cut), [1, 1, 4, 4, 7, 7]);
    let timed = Slicing { ms: 30, ..count };
    // Unknown times go by rows, known ones by time.
    assert_eq!(timed.slices(2048, 0), 7);
    let cut = |micros| timed.slices(2048, micros);
    assert_eq!([225_000, 400_000, 20_000].map(cut), [8, 14, 1]);
    assert_eq!(cut(u64::MAX), 64);
    // Short pieces and a count of one never pause.
    assert_eq!(timed.slices(64, 80_000), 1);
    assert_eq!(Slicing { count: 1, ..timed }.slices(2048, 225_000), 1);
}
