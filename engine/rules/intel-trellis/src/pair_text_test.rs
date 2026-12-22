//! Preprocessed text checks for the dense pair decode knob.

use crate::dense_meta;

/// Every unsplit dense entry: `k2`, book, rows and tile read.
fn unsplit_entries() -> Vec<(u32, u32, usize, usize)> {
    let mut all = Vec::new();
    for k2 in [4u32, 6, 8] {
        for book in 0..5u32 {
            for rows in [1usize, 2, 4, 8, 16] {
                for tile_read in 0..=1usize {
                    all.push((k2, book, rows, tile_read));
                }
            }
        }
    }
    all
}

/// FNV-1a of the preprocessed kernel text.
fn text_digest(text: &str) -> Option<u32> {
    let pre = crate::testutil::multi_host::preprocess(text)?;
    Some(
        pre.bytes()
            .fold(2166136261u32, |h, b| (h ^ u32::from(b)).wrapping_mul(16777619)),
    )
}

/// Preprocessed text of every unsplit entry at one knob value.
fn unsplit_digests(pair_decode: usize, tag: &str) -> Option<Vec<u32>> {
    let all = unsplit_entries();
    let texts: Vec<String> = all
        .iter()
        .map(|&(k2, book, rows, tile_read)| {
            dense_meta(k2, book, rows, 1, tile_read, pair_decode, false)
                .0
                .to_string()
        })
        .collect();
    let done = std::sync::Mutex::new(vec![0u32; texts.len()]);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let missing = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(text) = texts.get(i) else {
                    return;
                };
                let Some(d) = text_digest(text) else {
                    missing.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                };
                done.lock().unwrap()[i] = d;
            });
        }
    });
    if missing.load(std::sync::atomic::Ordering::Relaxed) {
        eprintln!("clang unavailable, skipping {tag}");
        return None;
    }
    Some(done.into_inner().unwrap())
}

/// Preprocessed text digests of main's unsplit dense kernels.
const MAIN_TEXT: [u32; 150] = [
    0x6f26b459, 0xa37a9cef, 0x45315ab9, 0x2d88c33b, 0x5327b09d,
    0x11778ee3, 0x6e15fba5, 0x39dd521b, 0xbd09ab53, 0x0755b5a9,
    0xd2e42059, 0x76b928ef, 0x6e6e0981, 0xe2442813, 0xbfb37591,
    0x8c7fae27, 0x8ebecc29, 0x460a186f, 0x7657c975, 0x8cc6286b,
    0x3d326da9, 0x67cc1bdf, 0xd3b9d79d, 0xd279cf0f, 0x87303b11,
    0xed34d7a7, 0x687979b9, 0xfe94901f, 0x4d7db107, 0x78268d0d,
    0x2016fb71, 0x164f8f97, 0x12704ba5, 0x4642b5a7, 0x6ea66a95,
    0x9a4be68b, 0xb2ddea55, 0xbba9306b, 0x3c3f19b5, 0xc5e76bab,
    0x17a04ec1, 0x40082b87, 0x41dcde19, 0x8988129b, 0x9430a81d,
    0xcf301a63, 0x5fdd0965, 0xd40812db, 0xd2b3ccbb, 0x1460f0a1,
    0xd19c2d1d, 0x8b37e465, 0x1315c6dd, 0xfe287141, 0xfc931b21,
    0x3f5c0059, 0x2d259639, 0x358d3951, 0x153d190b, 0xc1fd81ff,
    0xa4568af1, 0x02facaf9, 0x7c337631, 0xcfb656f5, 0xea750c31,
    0x0c5ce209, 0x36c0edb9, 0x7e4924d1, 0x7f05ace5, 0xb6cdac5d,
    0x465c7ce5, 0x5dc1249d, 0xe5de6409, 0x7aac117d, 0xe7c1605d,
    0x7aa20da5, 0xe710a115, 0x9fb3f95d, 0xfceb544f, 0x64df3ba3,
    0x8cda8959, 0xcf543b31, 0xbc55d535, 0x1de152c9, 0x10974135,
    0xe9abebad, 0xd87d8705, 0xf7d77ead, 0x9f621085, 0xd0ba0d7d,
    0xbdd92d4d, 0xe86ab875, 0x72b0dec5, 0x97b011b9, 0x2a0a2789,
    0x24dfb7b1, 0x17d0e0e1, 0xa79af849, 0xab826c83, 0xb8051b87,
    0xddc02a61, 0x085e3f73, 0xab163a61, 0xf964ee2f, 0x9c46ced5,
    0xeadc3e07, 0x01b97e5d, 0x18e7072f, 0xe47b4343, 0xffff5445,
    0x90b0c459, 0xa6332b4b, 0xbb637a01, 0x6c0bfb4f, 0xde883cc1,
    0xaf485cfb, 0x4a34b9f9, 0xf9007bd3, 0x1128489d, 0x0fc49d87,
    0x890519c9, 0x63c3ed5b, 0xb9777d3d, 0x6d1797f3, 0x4fde3821,
    0x9d4a485b, 0x3a263fc9, 0x1ee8f243, 0xa409cc77, 0x0540c681,
    0x82316721, 0x36a65333, 0x170632f5, 0x2163176b, 0x582c79b5,
    0x0a0809e7, 0xf6e01835, 0x5dce8127, 0x04c9f9bd, 0x7bfadf27,
    0x2ee10ec9, 0x05131a5b, 0x04f6f8c1, 0xdefe440f, 0x119527f5,
    0x3f94ee27, 0x52de31dd, 0xd917eeaf, 0xb366f5ab, 0x07a061cd,
];

/// Digests of the branch's paired text, before the knob.
const BRANCH_TEXT: [u32; 150] = [
    0xaa666ec3, 0x616f7861, 0x8d393fdb, 0xa8a3d295, 0xb7861a3f,
    0x52b6db6d, 0xbbb6c39f, 0xd72b1a65, 0x15299745, 0xd4ae9b9b,
    0x9f52678b, 0xd6311189, 0x3631ae03, 0xafae116d, 0x7281fe03,
    0x71dc07d1, 0x38a19c1b, 0x130714f1, 0x64237f77, 0xb74bd51d,
    0xb3e82d33, 0x0b197bb1, 0xc46ecdee, 0xa5fe9814, 0x889b6c36,
    0x48ece278, 0x739a0106, 0x7aff9fc8, 0x69f181ee, 0x9ab66db8,
    0xf26d76f3, 0xf321a0e1, 0x629e24cf, 0x99eea139, 0xf00954bf,
    0xf201b1ed, 0x3739f88f, 0xcb071335, 0x1cf1f637, 0x530db2dd,
    0x696aa0eb, 0xa3b0bae9, 0x164d0193, 0xf9da8b1d, 0xb7003777,
    0x12d9ecd5, 0x9ee3f497, 0x7a22e64d, 0x05d09895, 0x88acf60b,
    0x034df2ff, 0x036696bb, 0xdb927017, 0x03c8635f, 0x01b6722b,
    0x07043447, 0xd0aa5b1b, 0xced1043f, 0xc1bde66d, 0x4470f575,
    0x66ac36b3, 0x229281df, 0x124b9d53, 0xd5da0c0b, 0xd8f1a3e3,
    0x0980acaf, 0x0a42258b, 0x08d9f74f, 0x555d9487, 0x25be82ab,
    0x7b203ed7, 0x0f424083, 0x89514c6a, 0xa4b39a52, 0x4ada2862,
    0xd9dd4366, 0x5d4a8fa2, 0xe9d663ce, 0xb9e184c6, 0x805e958e,
    0x86970bcb, 0xc7e724a7, 0x2e85dfff, 0xdcd0ee57, 0x4f6f699f,
    0xeb3daacb, 0x18799fdf, 0x4df57b33, 0xf738ac67, 0x97e9eb0b,
    0x2c14fc0f, 0xc777d50b, 0x69f12667, 0x2f4da80f, 0xad241cdb,
    0xe1845a57, 0xa860f92b, 0xa36e8b6f, 0x796dbb0d, 0x32f76395,
    0xa0410b23, 0x781b35ad, 0x359d00bb, 0x5ad1ea91, 0x1bf2270f,
    0x1b3250d9, 0x7a2c716f, 0x12b78221, 0x517b64f5, 0x708e301f,
    0xd25ad57b, 0x935ef3d5, 0x3ab54113, 0x789f89e9, 0xa906b563,
    0xb1266f45, 0x464ebbbb, 0xd4be8d45, 0xa123f29f, 0x133c6889,
    0xb806f59b, 0xf43aed25, 0xd7edca16, 0x80edb388, 0x8d5b5c2e,
    0x31ce445c, 0xa840e93e, 0xe090027c, 0x8bd4eede, 0xb89aca8c,
    0xab09acb3, 0x344036ad, 0x68065a8f, 0xa24d55ed, 0x38a539af,
    0x863a7979, 0x7e75721f, 0x14195231, 0xb6a8277f, 0xe68fff69,
    0xce5f2e6b, 0x32446ca5, 0x7dc5b193, 0x3db42669, 0x8c7914c7,
    0x3f1e8531, 0x95b12867, 0xec8b96d9, 0x0bb0e985, 0x3767fe4f,
];

/// Checks one knob value's digests against its pins.
fn check_digests(pair_decode: usize, pins: &[u32; 150], tag: &str) {
    let Some(got) = unsplit_digests(pair_decode, tag) else {
        return;
    };
    let all = unsplit_entries();
    for (i, &(k2, book, rows, tile_read)) in all.iter().enumerate() {
        assert_eq!(
            got[i], pins[i],
            "k2={k2} book={book} rows={rows} tile_read={tile_read}"
        );
    }
}

/// Knob off reproduces main's preprocessed text for every unsplit entry.
#[test]
fn pair_decode_off_matches_main() {
    check_digests(0, &MAIN_TEXT, "the pair decode off text");
}

/// Knob on compiles the branch's paired text for every unsplit entry.
#[test]
fn pair_decode_on_matches_branch() {
    check_digests(1, &BRANCH_TEXT, "the pair decode on text");
}
