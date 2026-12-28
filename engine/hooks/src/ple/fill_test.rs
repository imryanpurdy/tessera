use crate::ple_test::row as r;
use crate::{PleConfig, PleRowFormat, PleStore, Row};
use tessera_graph::Bf16;
use tessera_interp::Tensor;
use tessera_testkit::Scratch;

type Place<'a> = (Option<(usize, usize)>, Option<&'a [u32]>);

/// A loan that holds junk.
fn junk(shape: &[usize]) -> Option<Tensor> {
    let floats = shape.iter().product();
    Some(Tensor::f32(shape.to_vec(), vec![f32::NAN; floats]))
}

fn bits(t: &Tensor) -> (Vec<usize>, Vec<u32>) {
    let floats = t.floats().unwrap();
    (
        t.shape.clone(),
        floats.iter().map(|x| x.to_bits()).collect(),
    )
}

/// Both stores see the same launches, one fills loans.
fn check(cfg: &PleConfig, launches: &[(Vec<Row>, usize, Place)]) {
    let [mut new, mut lent] = [0; 2].map(|_| PleStore::open(cfg.clone()).unwrap());
    for (at, (rows, filled, (own, inv))) in launches.iter().enumerate() {
        let want = new.fill_owned_inv(rows, *filled, *own, *inv).unwrap();
        let got = lent.fill_lent(rows, *filled, (*own, *inv), &mut junk);
        assert_eq!(bits(&got.unwrap()), bits(&want), "launch {at}");
        let tokens: Vec<u32> = rows.iter().map(|r| r.token).collect();
        let want = new.fill_tokens(&tokens, *filled).unwrap();
        let got = lent.fill_tokens_lent(&tokens, *filled, &mut junk);
        assert_eq!(bits(&got.unwrap()), bits(&want), "tokens {at}");
    }
}

/// Whatever a loan held, its rows are the same.
#[test]
fn loans_hold_rows() {
    let dir = Scratch::new("ple-loan");
    let first = vec![r(0, 1, 0), r(0, 2, 1), r(0, 2, 1), r(1, 5, 0), r(1, 6, 1)];
    let more: Vec<Row> = (0..8u32).map(|i| r(0, (i * 3) % 15, 2 + i)).collect();
    let back = [7u32, 6, 5, 4, 3, 2, 1, 0];
    let launches = [
        (first.clone(), 5, (None, None)),
        (first.clone(), 12, (None, None)),
        (first.clone(), 12, (Some((3, 6)), None)),
        (first, 12, (Some((9, 12)), None)),
        (more.clone(), 8, (None, Some(&back[..]))),
        (more, 12, (None, Some(&back[..]))),
        (Vec::new(), 4, (None, None)),
    ];
    let (_, mut hashed) = super::ple_table_in(&dir);
    hashed.stop_at_eos = false;
    check(&hashed, &launches);
    // Tokens from 6 on have no row.
    let mut short = super::ple_table_in(&dir).1;
    let table = &mut short.tables[0];
    (table.multipliers, table.offsets) = (Vec::new(), vec![0]);
    table.vocab_sizes = vec![6];
    check(&short, &launches);
    check(&super::engram_tables(&dir, 2), &launches);
}

/// Many rows, which several threads look up.
#[test]
fn wide_loans_match() {
    let (dir, rows, dim) = (Scratch::new("ple-wide-loan"), 1024usize, 768usize);
    let path = dir.join("table.bin");
    let value = |i: usize| Bf16::from((i as f32 * 0.37).sin()).0.to_le_bytes();
    let raw: Vec<u8> = (0..rows * dim).flat_map(value).collect();
    std::fs::write(&path, raw).unwrap();
    let cfg = PleConfig::direct(path, 0, PleRowFormat::Bf16, rows, dim, rows);
    let piece = |from: usize| -> Vec<Row> {
        let token = |i: usize| ((from + i * 7) % rows) as u32;
        (0..1000)
            .map(|i| r(0, token(i), (from + i) as u32))
            .collect()
    };
    let launches = [0, 1000, 2000].map(|from| (piece(from), 1024, (None, None)));
    check(&cfg, &launches);
}
