//! FP8 listed attention: parity, row invariance and plan tests.

use tessera_gpukit::testing;
use tessera_graph::Bf16;
use tessera_intel_attention::testutil::{
    Build, Case, Host, Inputs, early_on_card, fp8_compile_gate, fp8_ordered_compile,
    fp8_ordered_keys, fp8_ordered_rows, fp8_ordered_splits, fp8_plan_gate, intel_settings,
    listed_bounds, listed_on_card, listed_on_host, listed_plans, ordered_on_card, reference,
    tiles_compile_gate, tiles_plan_gate,
};
use tessera_lower::Settings;

const TILES: &str = include_str!("../src/listed_fp8_tiles.kernel");
const KERNEL: &str = concat!(
    include_str!("../src/listed_fp8.kernel"),
    include_str!("../src/listed_fp8_tiles.kernel")
);

/// The decode build of the served model, f32 out.
const DECODE: Build = Build {
    share: 4,
    splits: 16,
    blocks: 0,
    near: 0,
    paged: true,
    q_bf16: true,
    out_bf16: false,
    order: false,
    rounds: 1,
};

/// Rows from position `first` on, shared by `seqs` users.
fn case(rows: usize, seqs: usize, first: u32, picks: Option<usize>, seed: u64) -> Case {
    let (row, seqs) = (0..rows as u32, seqs as u32);
    Case {
        slots: row.clone().map(|r| r % seqs).collect(),
        positions: row.map(|r| first + r / seqs).collect(),
        keys: 2048,
        heads: 4,
        kv_heads: 1,
        picks,
        page: 64,
        extreme: false,
        q_bf16: true,
        seed,
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0;
    words.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// Largest gap to the reference over the largest value.
fn gap(host: &Host, i: &Inputs) -> f32 {
    let (got, want) = (floats(&host.run(i)), reference(i));
    assert_eq!(got.len(), want.len());
    let most = i.stored(&i.v).iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let far = got.iter().zip(&want).map(|(g, w)| (g - w).abs());
    let worst = far.fold(0.0f32, |m, x| if x.is_nan() { f32::NAN } else { m.max(x) });
    worst / most
}

#[test]
fn matches_the_reference() {
    let Some(host) = Host::new(DECODE, KERNEL, "decode") else {
        return;
    };
    let listed = Some(2048);
    let mut cases = vec![
        case(1, 1, 0, None, 1),
        case(4, 1, 39, None, 2),
        case(4, 2, 1099, None, 3),
        case(8, 2, 1099, listed, 4),
        case(4, 1, 2044, listed, 5),
        case(4, 1, 1500, Some(300), 6),
    ];
    // Every FP8 code, keys and values up to 448.
    cases.push(Case {
        extreme: true,
        ..case(4, 1, 1099, listed, 7)
    });
    cases.push(Case {
        extreme: true,
        page: 16,
        ..case(4, 1, 2040, None, 8)
    });
    cases.push(Case {
        heads: 8,
        kv_heads: 2,
        ..case(4, 1, 700, listed, 9)
    });
    for c in &cases {
        let i = c.inputs();
        let far = gap(&host, &i);
        eprintln!("rows={} first={} gap={far:e}", i.rows, i.positions[0]);
        assert!(far < 2e-5, "{far:e}: {c:?}");
    }
}

/// Bf16 output is the f32 output rounded once.
fn assert_rounds(wide: &Host, narrow: &Host, i: &Inputs) {
    let want: Vec<u8> = floats(&wide.run(i))
        .iter()
        .flat_map(|x| Bf16::from(*x).0.to_le_bytes())
        .collect();
    assert_eq!(narrow.run(i), want);
}

#[test]
fn forms_agree() {
    let Some(wide) = Host::new(DECODE, KERNEL, "wide") else {
        return;
    };
    let host = |b: Build, tag| Host::new(b, KERNEL, tag).unwrap();
    let i = case(4, 2, 900, Some(2048), 11).inputs();
    let want = wide.run(&i);
    let bf16 = Build {
        out_bf16: true,
        ..DECODE
    };
    assert_rounds(&wide, &host(bf16, "bf16"), &i);
    // Bf16 values held as f32 queries keep every bit.
    let f32_in = Build {
        q_bf16: false,
        ..DECODE
    };
    assert_eq!(host(f32_in, "f32in").run(&i), want);
    // Nor do rows that lie dense.
    let dense = Inputs {
        page: 0,
        k: [i.dense(&i.k), Vec::new()],
        v: [i.dense(&i.v), Vec::new()],
        table: Vec::new(),
        ..i.clone()
    };
    assert_eq!(
        host(
            Build {
                paged: false,
                ..DECODE
            },
            "dense"
        )
        .run(&dense),
        want
    );
}

/// Rows whose bits a smaller launch changes.
fn drift(host: &Host, i: &Inputs, all: &[u8], rows: &[usize]) -> usize {
    let run = all.len() / i.rows;
    let got = host.run(&i.rows(rows));
    let own = |(at, r): (usize, &usize)| got[at * run..][..run] != all[r * run..][..run];
    rows.iter().enumerate().filter(|x| own(*x)).count()
}

/// Cuts launches of 1 to 16 rows from `i`.
fn drifts(host: &Host, i: &Inputs) -> Vec<usize> {
    let all = host.run(i);
    let launches: [&[usize]; 7] = [
        &[0],
        &[37],
        &[5, 6],
        &[8, 9, 10, 11],
        &[63, 1, 2, 3, 4],
        &[40, 41, 42, 43, 44, 45, 46, 47],
        &[0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 49, 50, 51],
    ];
    launches
        .iter()
        .map(|rows| drift(host, i, &all, rows))
        .collect()
}

#[test]
fn rows_never_change_bits() {
    let Some(host) = Host::new(DECODE, KERNEL, "rows") else {
        return;
    };
    let listed = case(64, 16, 1500, Some(2048), 21).inputs();
    let whole = case(64, 16, 400, None, 22).inputs();
    for i in [&listed, &whole] {
        assert_eq!(drifts(&host, i), [0; 7]);
    }
    // A card holds four or sixteen heads of a row.
    let i = Case {
        heads: 16,
        ..case(2, 1, 1500, Some(2048), 23)
    }
    .inputs();
    let all = host.run(&i);
    let run = all.len() / 8;
    for first in 0..4 {
        let got = host.run(&i.heads(first * 4, 4));
        for row in 0..2 {
            assert_eq!(
                got[row * run..][..run],
                all[(row * 4 + first) * run..][..run]
            );
        }
    }
    // Control: a split that depends on the rows is caught.
    let order = "* LF_WARPS + get_sub_group_id();";
    let swapped = KERNEL.replace(order, "* LF_WARPS + (get_sub_group_id() ^ (units & 1u));");
    assert_ne!(swapped, KERNEL);
    let bad = Host::new(DECODE, &swapped, "rows-bad").unwrap();
    let seen = drifts(&bad, &whole);
    assert!(seen[0] > 0 && seen[4] > 0 && seen[2] == 0, "{seen:?}");
}

/// Ordered keys match full runs and reference.
#[test]
fn ordered_keys_agree() {
    fp8_ordered_keys(KERNEL);
}

/// Eight and four ordered splits keep parity.
#[test]
fn ordered_splits_agree() {
    fp8_ordered_splits(KERNEL, &[8, 4]);
}

/// Ordered keys keep row bits across batches.
#[test]
fn ordered_rows_agree() {
    fp8_ordered_rows(KERNEL, &[16, 8, 4]);
}

/// The prompt build for `picks` listed keys.
fn prompt(picks: usize, out_bf16: bool) -> Build {
    Build {
        blocks: picks.div_ceil(128),
        out_bf16,
        ..DECODE
    }
}

/// The DPAS prompt build, sixteen heads to a group.
fn tiles(near: usize, out_bf16: bool) -> Build {
    Build {
        share: 16,
        near,
        out_bf16,
        ..DECODE
    }
}

/// Prompt cases of `heads` heads. The last draws every code.
fn prompts(heads: usize) -> Vec<Case> {
    let mut cases = vec![
        case(6, 1, 1099, Some(2048), 31),
        case(5, 1, 38, None, 32),
        case(4, 1, 2044, None, 33),
        case(4, 2, 200, Some(2048), 34),
        case(4, 1, 1099, Some(2048), 35),
    ];
    cases[4].extreme = true;
    for c in &mut cases {
        c.heads = heads;
    }
    cases
}

/// The reference, row independence and the BF16 output.
fn check_prompts(build: Build, heads: usize) {
    let tag = format!("prompt-{heads}-{}", build.near);
    let Some(host) = Host::new(build, KERNEL, &tag) else {
        return;
    };
    for c in &prompts(heads) {
        let i = c.inputs();
        let far = gap(&host, &i);
        eprintln!("{tag} rows={} first={} gap={far:e}", i.rows, i.positions[0]);
        assert!(far < 2e-5, "{far:e}: {c:?}");
    }
    let rows = Case {
        heads,
        ..case(70, 1, 1000, Some(2048), 36)
    };
    let i = rows.inputs();
    let all = host.run(&i);
    assert_eq!(drift(&host, &i, &all, &[69, 3]), 0);
    let narrow = Build {
        out_bf16: true,
        ..build
    };
    let bf16 = Host::new(narrow, KERNEL, &format!("{tag}-bf16")).unwrap();
    assert_rounds(&host, &bf16, &i.rows(&[0, 1, 2, 3]));
}

#[test]
fn prompts_match_the_reference() {
    check_prompts(prompt(2048, false), 4);
}

#[test]
fn tiles_match_the_reference() {
    check_prompts(tiles(1, false), 16);
    check_prompts(tiles(2, false), 16);
}

/// Rows of 32 heads take two groups.
fn wide(kv_heads: usize) -> Inputs {
    let c = Case {
        heads: 32,
        kv_heads,
        ..case(3, 1, 1099, Some(2048), 37)
    };
    c.inputs()
}

#[test]
fn tiles_split_heads() {
    let Some(host) = Host::new(tiles(1, false), KERNEL, "tiles-heads") else {
        return;
    };
    for kv_heads in [1, 2] {
        let far = gap(&host, &wide(kv_heads));
        eprintln!("32 heads, {kv_heads} KV heads: gap={far:e}");
        assert!(far < 2e-5, "{far:e}");
    }
    // Control: keys or values of the first KV head show.
    for pool in ["k", "v"] {
        let from = format!("lf_at({pool}, {pool}_host, e.krow, e.tier, kv_heads, r.kv_head)");
        assert_eq!(TILES.matches(&from).count(), 1, "{from}");
        let broken = TILES.replace(&from, &from.replace("r.kv_head", "0u"));
        let broken = KERNEL.replace(TILES, &broken);
        let host = Host::new(tiles(1, false), &broken, &format!("tiles-kv-{pool}")).unwrap();
        let far = gap(&host, &wide(2));
        eprintln!("{pool} of the first KV head: gap={far:e}");
        assert!(far > 2e-5, "{pool} hides: {far:e}");
    }
}

/// Rows that lie dense keep every bit.
#[test]
fn tiles_layouts_agree() {
    let Some(host) = Host::new(tiles(1, false), KERNEL, "tiles-paged") else {
        return;
    };
    let i = Case {
        heads: 16,
        ..case(4, 2, 900, Some(2048), 12)
    }
    .inputs();
    let dense = Inputs {
        page: 0,
        k: [i.dense(&i.k), Vec::new()],
        v: [i.dense(&i.v), Vec::new()],
        table: Vec::new(),
        ..i.clone()
    };
    let flat = Build {
        paged: false,
        ..tiles(1, false)
    };
    let flat = Host::new(flat, KERNEL, "tiles-dense").unwrap();
    assert_eq!(flat.run(&dense), host.run(&i));
}

/// Broken weights and sums must leave the reference.
#[test]
fn broken_tiles_caught() {
    let faults = [
        // Weights keep eight bits.
        ("        LT_MAD(acc[g], v, small);\n", ""),
        // Sums ignore a higher peak.
        ("            acc[g] *= keep;\n", ""),
        // One thread mixes a neighbour's dims.
        (
            "vload8(get_sub_group_id(), vp)",
            "vload8(get_sub_group_id() & 6u, vp)",
        ),
    ];
    let i = Case {
        heads: 16,
        ..case(6, 1, 1099, Some(2048), 31)
    }
    .inputs();
    for (n, (from, to)) in faults.into_iter().enumerate() {
        assert_eq!(KERNEL.matches(from).count(), 1, "{from}");
        let broken = KERNEL.replace(from, to);
        let Some(host) = Host::new(tiles(1, false), &broken, &format!("tiles-bad{n}")) else {
            return;
        };
        let far = gap(&host, &i);
        eprintln!("fault {n}: gap={far:e}");
        assert!(far > 2e-5, "fault {n} hides: {far:e}");
    }
}

/// A row that sees no listed key gives zero.
#[test]
fn unseen_is_zero() {
    for build in [DECODE, prompt(2048, false), tiles(1, false)] {
        let tag = format!("none{}-{}", build.blocks, build.near);
        let Some(host) = Host::new(build, KERNEL, &tag) else {
            return;
        };
        let mut i = Case {
            heads: build.share,
            ..case(4, 1, 500, Some(2048), 41)
        }
        .inputs();
        i.ids[2048..4096].fill(501 + 1);
        let out = floats(&host.run(&i));
        let row = out.len() / 4;
        assert!(out[row..2 * row].iter().all(|x| *x == 0.0));
        assert!(gap(&host, &i) < 2e-5);
    }
}

/// Rows keep their bits when longer ones join the launch.
#[test]
fn full_lists_agree() {
    for build in [DECODE, prompt(2048, false), tiles(1, false)] {
        check_full_lists(build);
    }
}

fn check_full_lists(build: Build) {
    // Contexts of 2,045 to 2,050 keys around the longest list.
    let mut i = Case {
        keys: 4096,
        heads: build.share,
        ..case(6, 1, 2044, Some(2048), 51)
    }
    .inputs();
    for (row, ids) in i.ids.chunks_mut(2048).enumerate() {
        let seen = 2045 + row as u32;
        for (p, id) in (0..).zip(ids) {
            *id = if p < seen { (p * 7 + 1) % seen } else { 4096 };
        }
    }
    i.ranked = true;
    let whole = Inputs {
        keys: 2048,
        from_list: false,
        ranked: false,
        ids: Vec::new(),
        ..i.rows(&[0, 1, 2, 3])
    };
    let tag = format!("full{}-{}", build.blocks, build.near);
    let Some(host) = Host::new(build, KERNEL, &tag) else {
        return;
    };
    let (ranked, want) = (host.run(&i), host.run(&whole));
    let (short, long) = ranked.split_at(want.len());
    assert_eq!(short, want);
    // Control: the list's own order rounds short rows differently.
    i.ranked = false;
    let given = host.run(&i);
    assert_ne!(&given[..want.len()], short);
    assert_eq!(&given[want.len()..], long);
}

/// Rows of other sites see a causal row's keys.
fn check_sites(build: Build) {
    let tag = format!("sites{}-{}", build.blocks, build.near);
    let Some(host) = Host::new(build, KERNEL, &tag) else {
        return;
    };
    let at = |first, seqs| {
        let c = case(4, seqs, first, None, 61);
        let heads = build.share;
        Case { heads, ..c }.inputs()
    };
    // A row that sees three more keys is later.
    let late = at(903, 1);
    let mut ahead = late.clone();
    ahead.positions.iter_mut().for_each(|p| *p -= 3);
    assert_ne!(host.run(&ahead), host.run(&late));
    ahead.window[1] = 3;
    assert_eq!(host.run(&ahead), host.run(&late));
    // The last rows stop at the last key.
    let mut last = at(2044, 1);
    let want = host.run(&last);
    last.window[1] = u32::MAX;
    let got = host.run(&last);
    let row = want.len() / 4;
    assert_eq!(got[3 * row..], want[3 * row..]);
    // Plain rows are the last ones of each slot.
    let ragged = Inputs {
        slots: vec![0, 0, 1, 1],
        positions: vec![2046, 2047, 2046, 2047],
        ..at(2046, 2)
    };
    let plain = Inputs {
        ragged: false,
        queries: 2,
        slots: vec![9; 4],
        positions: vec![9; 4],
        ..ragged.clone()
    };
    assert_eq!(host.run(&plain), host.run(&ragged));
}

#[test]
fn other_sites_agree() {
    for build in [DECODE, prompt(2048, false), tiles(1, false)] {
        check_sites(build);
    }
}

/// A head keeps its bits whoever shares its keys.
#[test]
fn shares_agree() {
    for blocks in [0, 16] {
        let of = |share| {
            let b = Build {
                share,
                blocks,
                ..DECODE
            };
            Host::new(b, KERNEL, &format!("share{share}-{blocks}"))
        };
        let Some(four) = of(4) else {
            return;
        };
        for i in [
            case(4, 2, 900, Some(2048), 62).inputs(),
            case(4, 1, 39, None, 63).inputs(),
        ] {
            let want = four.run(&i);
            for share in [1, 2] {
                let got = of(share).unwrap().run(&i);
                assert_eq!(got, want, "{share} heads, {blocks} blocks");
            }
        }
    }
}

/// Dropping the lowest mantissa bit of a key must show.
#[test]
fn wrong_decode_caught() {
    let broken = KERNEL.replacen("0x87f00000", "0x87e00000", 1);
    assert_ne!(broken, KERNEL);
    let Some(host) = Host::new(DECODE, &broken, "broken") else {
        return;
    };
    let far = gap(&host, &case(4, 1, 1099, Some(2048), 4).inputs());
    assert!(far > 1e-3, "{far:e}");
}

#[test]
fn plans_by_rows() {
    fp8_plan_gate();
    tiles_plan_gate();
}

#[test]
fn compiles_without_spill() {
    fp8_compile_gate();
    tiles_compile_gate();
}

/// Compiles ordered split and merge kernels without spills.
#[test]
fn ordered_compiles() {
    fp8_ordered_compile();
}

#[test]
fn card_data_on_host() {
    listed_on_host();
    listed_plans();
}

/// The card tests' bounds must catch lost keys and bits.
#[test]
fn card_bounds_catch_faults() {
    listed_bounds();
}

fn on_card(test: impl Fn(&Settings)) {
    if testing::intel_requested() {
        testing::require_gpu();
        test(&intel_settings());
    } else {
        println!("skipped without a card");
    }
}

#[test]
fn early_rows_on_card() {
    on_card(|s| early_on_card(s, false));
}

/// Only servers with a host pool read such pages.
#[test]
fn host_pages_on_card() {
    on_card(|s| early_on_card(s, true));
}

/// Prints the card's times by rows and keys.
#[test]
fn times_on_card() {
    on_card(listed_on_card);
}

/// Times ordered splits on the card.
#[test]
fn ordered_splits_card() {
    on_card(ordered_on_card);
}
