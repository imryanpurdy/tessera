//! Other ways to run a launch, bit for bit.

use super::card::{inputs, weights};
use super::host::{Case, joined, run_rows};
use super::joins::{GROUPS, SIDES, Stored, alone, cut, differing, join_tile, mat, part, sum_tile};
use super::wide::wide_inputs;
use super::{chip_tile, chip_tune, compile_all, have_tool};
use crate::tile::{Entry, Kind, Tile};

/// The text that all shapes share, by moves and steps.
const WAYS: [&[&str]; 2] = [
    &["intel_xrows:one=1"],
    &["intel_xrows:one=1", "intel_xrows:short=0"],
];

fn is_one(specs: &[&str]) -> bool {
    specs.contains(&"intel_xrows:one=1")
}

/// Joined groups keep their bits in every way.
pub fn joined_ways(groups: std::ops::Range<usize>) {
    if !have_tool("clang") {
        return;
    }
    // Whole outputs too, so tile numbers grow past one group.
    let whole: (&[Stored], usize) = (GROUPS[0].0, 192);
    let small = GROUPS[..4].iter().map(|g| (cut(g.0, 16), g));
    let all: Vec<_> = small.chain([(whole.0.to_vec(), &whole)]).collect();
    for (i, (group, (full, k))) in all.iter().enumerate().skip(groups.start).take(groups.len()) {
        let xy = [i % 2 == 0, false];
        let mats: Vec<_> = group.iter().map(|g| mat(*g, *k)).collect();
        let ws: Vec<_> = group.iter().map(|g| weights(g.0, [g.1, *k])).collect();
        let x = inputs(*k, xy[0]);
        let mut given: Vec<&[u8]> = ws.iter().map(Vec::as_slice).collect();
        given.extend(group.iter().map(|_| x.as_slice()));
        let run = |specs: &[&str]| {
            let tile = join_tile(full, *k, xy, specs);
            assert_eq!(tile.one, is_one(specs), "{specs:?}");
            joined(&tile, &mats, &given, &[]).expect("a joined launch")
        };
        let (_, want) = run(&[]);
        for specs in WAYS {
            let (found, got) = run(specs);
            let off = differing(&got, &want);
            eprintln!("K {k}, {} outputs, {specs:?}: {off} differ", got.len());
            assert_eq!([found.moved, off as u64], [0, 0], "{group:?} {specs:?}");
        }
    }
}

/// A launch without the first matrix keeps the others' bits.
pub fn fewer_parts(k: usize) {
    if !have_tool("clang") {
        return;
    }
    let group = GROUPS[0].0;
    let ws: Vec<_> = group.iter().map(|g| weights(g.0, [g.1, k])).collect();
    let (xy, x) = ([true, true], inputs(k, true));
    let run = |from: usize, specs: &[&str]| {
        let tile = join_tile(&group[from..], k, xy, specs);
        assert_eq!(tile.one, is_one(specs), "{specs:?}");
        let mats: Vec<_> = group[from..].iter().map(|g| mat(*g, k)).collect();
        if tile.one {
            let at = tile.layout(&mats, None);
            eprintln!(
                "{} parts: crew {:?} cut {:?} parts {:?}",
                mats.len(),
                at.crew,
                at.cut,
                at.parts
            );
        }
        let mut given: Vec<&[u8]> = ws[from..].iter().map(Vec::as_slice).collect();
        given.extend(mats.iter().map(|_| x.as_slice()));
        let (found, out) = joined(&tile, &mats, &given, &[]).expect("a joined launch");
        assert_eq!(found.moved, 0, "{specs:?}: bits follow the row count");
        out
    };
    let first = 16 * group[0].1;
    // The usual text, then two that all shapes share.
    for specs in [&[], WAYS[0], WAYS[1]] {
        let (all, fewer) = (run(0, specs), run(1, specs));
        let mut from = 0;
        for (form, n) in &group[1..] {
            let own = from..from + 16 * n;
            let off = differing(&all[first..][own.clone()], &fewer[own]);
            eprintln!(
                "{form} {n}x{k} of 4 and of 3, {specs:?}: {} outputs, {off} differ",
                16 * n
            );
            assert_eq!(off, 0, "{form} {n}x{k} {specs:?}");
            from += 16 * n;
        }
        assert_eq!(all.len(), first + fewer.len());
        // Outputs of another matrix must be seen.
        let off = differing(&all[..fewer.len()], &fewer);
        assert!(off > fewer.len() / 2, "a shifted part went unseen");
    }
}

/// The same for 17 to 64 rows, in the shared text.
pub fn fewer_wide(k: usize) {
    if !have_tool("clang") {
        return;
    }
    let group = GROUPS[0].0;
    let ws: Vec<_> = group.iter().map(|g| weights(g.0, [g.1, k])).collect();
    let x = wide_inputs(64, k, true, 0x5EED_7007);
    let tune = chip_tune(WAYS[0]);
    let kind = Kind::of("mxfp8", k).expect("a kind");
    let run = |from: usize, m: usize| {
        let shapes: Vec<_> = group[from..].iter().map(|g| [g.1, k]).collect();
        let mats: Vec<_> = group[from..].iter().map(|g| mat(*g, k)).collect();
        let entry = Entry::Parts {
            count: mats.len(),
            second: 0,
        };
        let tile = Tile::new(&tune, entry, [kind; 2], &shapes, [true; 2], m);
        assert!(tile.one && tile.chunks == m.div_ceil(16), "{m} rows");
        let mut given: Vec<&[u8]> = ws[from..].iter().map(Vec::as_slice).collect();
        given.extend(mats.iter().map(|_| &x[..m * k * 2]));
        run_rows(&tile, &mats, &[m], &given, &[]).expect("a joined launch")
    };
    for m in [17, 33, 64] {
        let (all, fewer) = (run(0, m), run(1, m));
        let first = m * group[0].1;
        assert_eq!(all.len(), first + fewer.len());
        let off = differing(&all[first..], &fewer);
        eprintln!(
            "{m} rows of 4 and of 3: {} outputs, {off} differ",
            fewer.len()
        );
        assert_eq!(off, 0, "{m} rows");
        // Outputs of another matrix must be seen.
        let off = differing(&all[..fewer.len()], &fewer);
        assert!(off > fewer.len() / 2, "a shifted part went unseen");
    }
}

/// Added products keep their bits in every way.
pub fn sum_ways(sums: &[([usize; 2], usize)]) {
    if !have_tool("clang") {
        return;
    }
    for (i, (ks, n)) in sums.iter().copied().enumerate() {
        let xy = SIDES[i % 2];
        let mats = ks.map(|k| mat(("mxfp8", n), k));
        let ws = ks.map(|k| weights("mxfp8", [n, k]));
        let xs = ks.map(|k| inputs(k, xy[0]));
        let given = [&ws[0][..], &ws[1], &xs[0], &xs[1]];
        let run = |specs: &[&str]| {
            let tile = sum_tile(ks, xy, xy[1], specs);
            assert_eq!(tile.one, is_one(specs), "{specs:?}");
            joined(&tile, &mats, &given, &[]).expect("a joined sum")
        };
        let (_, want) = run(&[]);
        for specs in WAYS {
            let (found, got) = run(specs);
            let off = differing(&got, &want);
            assert_eq!([found.moved, off as u64], [0, 0], "{ks:?} {n} {specs:?}");
        }
    }
}

/// One matrix, clamped or not, keeps its bits.
pub fn single_ways(cases: std::ops::Range<usize>) {
    if !have_tool("clang") {
        return;
    }
    for (form, [full, n, k], clamp, xy) in [
        ("mxfp8", [2304, 38, 1024], None, SIDES[1]),
        ("mxfp8", [3072, 22, 192], None, SIDES[2]),
        ("bf16", [512, 14, 768], None, SIDES[1]),
        ("mxfp8", [1024, 22, 1024], Some(true), SIDES[0]),
        ("mxfp8", [1024, 14, 1024], Some(false), SIDES[1]),
    ][cases]
        .iter()
        .copied()
    {
        let (w, x) = (weights(form, [n, k]), inputs(k, xy[0]));
        let mut base = part((form, full), n, k, xy);
        base.tile.entry = Entry::Single { clamp };
        let want = alone(&base, &[&w, &x]);
        for specs in WAYS {
            let kinds = base.tile.kinds;
            let tile = Tile::new(
                &chip_tune(specs),
                base.tile.entry,
                kinds,
                &[[full, k]],
                xy,
                1,
            );
            assert_eq!(tile.one, is_one(specs), "{specs:?}");
            let got = match tile.one {
                true => {
                    let mats = [mat((form, n), k)];
                    joined(&tile, &mats, &[&w, &x], &[]).expect("a launch").1
                }
                false => alone(&Case { tile, ..base }, &[&w, &x]),
            };
            let off = differing(&got, &want);
            assert_eq!(off, 0, "{form} {n}x{k} {clamp:?} {specs:?}");
        }
    }
}

/// Threads that take another tile's place must be seen.
pub fn way_controls_fail() {
    if !have_tool("clang") {
        return;
    }
    let (group, k): (&[Stored], _) = (&[("mxfp8", 24), ("mxfp8", 40)], 768);
    let xy = [true, false];
    let tile = join_tile(group, k, xy, WAYS[0]);
    let mats: Vec<_> = group.iter().map(|g| mat(*g, k)).collect();
    let ws: Vec<_> = group.iter().map(|g| weights(g.0, [g.1, k])).collect();
    let x = inputs(k, true);
    let given = [&ws[0][..], &ws[1], &x, &x];
    let run = |edits: &[(&str, &str)]| joined(&tile, &mats, &given, edits);
    let (_, right) = run(&[]).expect("the shared text");
    for edit in [
        ("own * (TILE * STRIPS * 16u)", "0u"),
        ("tile -= first;", "tile -= first == 0u ? 0u : first - 1u;"),
        // Partial sums in another order round differently.
        ("sum + strip[i]", "sum + strip[split - 1u - i]"),
    ] {
        let missed = run(&[edit]).is_ok_and(|(_, out)| differing(&out, &right) == 0);
        assert!(!missed, "{edit:?} went unseen");
    }
}

/// The shared text fits 128 registers.
pub fn way_texts_compile() {
    let tile = |xy, specs| chip_tile("mxfp8", [2304, 3072], xy, specs);
    let each = WAYS.map(|specs| [[true; 2], [false; 2]].map(|xy| tile(xy, specs)));
    compile_all(&each.concat());
}
