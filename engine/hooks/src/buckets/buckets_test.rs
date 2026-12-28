use super::{context_bucket, row_bucket, share_rows};

#[test]
fn buckets_round_up() {
    assert_eq!(context_bucket(1, 2048), 2048);
    assert_eq!(context_bucket(256, 2048), 2048);
    assert_eq!(context_bucket(2048, 2048), 2048);
    assert_eq!(context_bucket(1, 1024), 256);
    assert_eq!(context_bucket(300, 1024), 512);
    for n in 1..=9 {
        assert_eq!(row_bucket(n), n);
    }
    // 32 slots of MTP-2 verify plan 96 rows, not 128.
    let rows = [
        0, 10, 12, 13, 64, 65, 96, 97, 250, 257, 2049, 3073, 5391, 6145,
    ];
    let want = [
        1, 12, 12, 16, 64, 96, 96, 128, 256, 512, 3072, 4096, 6144, 8192,
    ];
    for (n, want) in rows.into_iter().zip(want) {
        assert_eq!(row_bucket(n), want, "{n}");
    }
}

/// Every own row fits, and short queues go first.
#[test]
fn steps_share_rows() {
    assert_eq!(share_rows(&[80, 0, 3], (0, 0)), [80, 0, 3]);
    assert_eq!(share_rows(&[80, 0, 3], (0, 16)), [80, 0, 3]);
    assert_eq!(share_rows(&[33, 0, 3], (64, 0)), [33, 0, 3]);
    assert_eq!(share_rows(&[16; 4], (64, 0)), [16, 16, 16, 12]);
    assert_eq!(share_rows(&[80, 0, 3, 5], (16, 0)), [4, 0, 3, 5]);
    // One answer launches its own row and 15 queued ones.
    assert_eq!(share_rows(&[80], (64, 16)), [15]);
    assert_eq!(share_rows(&[33, 0, 3, 15], (64, 16)), [15, 0, 3, 15]);
    assert_eq!(share_rows(&[80; 5], (64, 16)), [15, 15, 15, 14, 0]);
    assert_eq!(share_rows(&[80, 2], (64, 1)), [0, 0]);
    assert_eq!(share_rows(&[80, 2], (8, 16)), [4, 2]);
    let mut crowd = [0; 64];
    crowd[5] = 12;
    for cut in [(64, 0), (64, 16), (8, 0)] {
        assert_eq!(share_rows(&crowd, cut), [0; 64]);
    }
}
