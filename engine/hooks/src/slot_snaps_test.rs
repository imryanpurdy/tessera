use crate::kept::Kept;
use crate::{ColdCuts, Lanes, Request, Row, SnapTrack};
use crate::{cut_start, prefill_len, prompt_tail_split, split_len};
use std::collections::HashMap;

fn row(slot: u32, pos: u32) -> Row {
    crate::ple_test::row(slot, 0, pos)
}

/// Keeps a 40-row tail with snapshots.
pub(crate) fn keep_tail(
    kept: &mut Kept,
    tok: Vec<u32>,
    snaps: Vec<(usize, u32)>,
    drop: usize,
) -> u32 {
    let a = kept.admit_exact_snap(&tok, drop).unwrap();
    if drop == 0 {
        kept.grow(a.slot, tok.len()).unwrap();
    }
    kept.finish_exact_snaps(a.slot, tok, snaps, 40);
    a.slot
}

type Host = (Vec<(u32, u32)>, usize);
fn room(h: &mut Host, n: usize) -> bool {
    h.0.len() + n <= h.1
}
fn clear(h: &mut Host, s: u32, keep: &[u32]) {
    h.0.retain(|x| x.0 != s || keep.contains(&x.1));
}

fn check_churn(kept: &mut Kept, host: &mut Host, slots: usize, t: u32, cap: usize) -> [u32; 2] {
    host.1 = cap;
    let pair = [t, t + 50].map(|x| (x, kept.admit_exact_snap(&[x; 40], 0).unwrap().slot));
    let last = pair.map(|p| p.1);
    let mut snaps = [Vec::new(), Vec::new()];
    for (pos, id) in [(10, 6), (20, 7), (30, 4)] {
        for (&(_, slot), s) in pair.iter().zip(&mut snaps) {
            if room(host, crate::snap_need(id, slots)) {
                host.0.push((slot, id));
                s.push((pos, id));
            }
        }
    }
    for ((x, slot), s) in pair.into_iter().zip(snaps) {
        assert!(s.contains(&(30, 4)) && host.0.len() <= host.1);
        kept.finish_exact_snaps(slot, vec![x; 40], s, 40);
        kept.release(host, slot, room, clear);
        assert!(slot == last[1] || host.0.contains(&(last[1], 4)));
    }
    let held = |s: u32| kept.snap_ids(s).iter().all(|&id| host.0.contains(&(s, id)));
    assert!((0..slots as u32).all(held));
    last
}

/// Evicted tails release snapshots and marks spare tails.
#[test]
fn evicted_tails() {
    let mut k = Kept::paged(2, 64, 4, 16);
    let a = keep_tail(&mut k, vec![1; 40], vec![(20, 6)], 0);
    assert_eq!((k.snap_ids(a), k.take_gone()), (vec![6], vec![]));
    let b = k.admit_exact_snap(&[2; 60], 0).unwrap();
    k.grow(b.slot, 60).unwrap();
    assert_eq!((b.slot != a, k.take_gone()), (true, vec![a]));
    assert!(k.snap_ids(a).is_empty());

    let short = |x| [7; 8].into_iter().chain([x; 10]).collect::<Vec<u32>>();
    let long = || [7; 8].into_iter().chain([1; 32]).collect::<Vec<u32>>();
    let (mut kept, mut plain) = (Kept::new(3, 64), Kept::new(3, 64));
    kept.hold_evicted();
    let a = keep_tail(&mut kept, long(), vec![(6, 0)], 39);
    let p = keep_tail(&mut plain, long(), vec![(6, 0)], 39);
    let c = kept.admit_exact_snap(&short(3), 17).unwrap();
    let ev = kept.take_evicted();
    assert_eq!((c.skip, kept.snap_ids(a), ev), (0, vec![0], None));
    kept.admit_exact_snap(&[5; 20], 19).unwrap();
    let d = kept.admit_exact_snap(&short(4), 17).unwrap();
    assert_eq!((d.slot, d.skip, d.restored), (a, 6, Some(0)));
    let gone = kept.take_evicted().map(|(s, t)| (s, t.len()));
    assert_eq!(gone, Some((a, 40)));
    assert_eq!(plain.admit_exact_snap(&short(3), 17).unwrap().slot, p);
    let (n, mut tr) = (131_072usize, crate::SnapTrack::default());
    for fed in (2048..=n).step_by(2048) {
        let id = tr.pick_id(fed, n, 64);
        tr.record(fed, id);
        assert!(tr.snaps.iter().filter(|&&(_, s)| s >= 6).count() <= 4);
    }
    assert!(tr.snaps.iter().any(|&(p, s)| s >= 6 && p == 4096));
    assert!(
        tr.snaps
            .iter()
            .any(|&(p, s)| s >= 6 && (8192..=57_344).contains(&p))
    );
    let s = crate::SnapTrack::adopted(vec![(4096, 6), (8192, 7), (12288, 8), (16384, 9)], Some(6));
    assert_eq!(s.next_landmark(), 7);
}

/// Idle drop order and prompt-end cap preservation.
#[test]
fn snap_cap_order() {
    let mut kept = Kept::new(2, 64);
    let s4 = || vec![(8, 2), (10, 6), (20, 7), (30, 4)];
    let x = keep_tail(&mut kept, vec![1; 40], s4(), 39);
    let y = keep_tail(&mut kept, vec![2; 40], s4(), 39);
    let old = x.max(y);
    let new = keep_tail(&mut kept, vec![1 + u32::from(y < x); 40], s4(), 39);
    assert_eq!(kept.drop_idle_snap(), Some(old));
    assert_eq!(kept.snap_ids(old), vec![2, 7, 4]);
    let rest: Vec<u32> = std::iter::from_fn(|| kept.drop_idle_snap()).collect();
    assert_eq!(rest, vec![old, new, new, old, new]);
    assert_eq!((kept.snap_ids(old), kept.snap_ids(new)), (vec![2], vec![2]));

    assert_eq!([3, 5, 6].map(|id| crate::snap_need(id, 2)), [0, 1, 3]);
    let (slots, mut host, mut last) = (6, (Vec::new(), 0), [0, 0]);
    let mut kept = Kept::new(slots, 64);
    for (t, cap) in [(1, 2), (2, 2), (3, 2), (4, 10)] {
        last = check_churn(&mut kept, &mut host, slots, t, cap);
    }
    assert_eq!(last.map(|s| kept.snap_ids(s)), [vec![4], vec![6, 7, 4]]);
}

#[test]
fn exact_tail_adopt() {
    let mut paged = Kept::paged(2, 64, 8, 16);
    let mut lanes = Lanes::new(16, 8, 2, 8);
    let s0 = paged.admit_exact_snap(&[1, 2, 3, 4], 3).unwrap().slot;
    let s1 = paged.admit_exact_snap(&[9, 8, 7], 2).unwrap().slot;
    let r0: Vec<Row> = (0..4).map(|p| row(s0, p)).collect();
    let r1: Vec<Row> = (0..3).map(|p| row(s1, p)).collect();
    paged.grow_rows(&r0, &mut lanes).unwrap();
    paged.grow_rows(&r1, &mut lanes).unwrap();
    paged.finish_exact_snaps(s0, vec![1, 2, 3, 4], vec![], 0);
    paged.finish_exact_snaps(s1, vec![9, 8, 7], vec![], 0);
    // Out-of-order continuations adopt their own physical slots.
    let a0 = paged.admit_exact_snap(&[1, 2, 3, 4, 5], 4).unwrap();
    assert_eq!((a0.slot, a0.skip), (s0, 4));
    let a1 = paged.admit_exact_snap(&[9, 8, 7, 6], 3).unwrap();
    assert_eq!((a1.slot, a1.skip), (s1, 3));
    assert_eq!(paged.totals().hits, 2);
}

/// Rows whose prompt nobody noted are cut as cold.
#[test]
fn unnoted_prompts_lead_none() {
    for noted in [false, true] {
        let mut kept = Kept::new(1, 64).with_slack(4);
        kept.set_cuts(ColdCuts {
            chunk: 32,
            last: 16,
            ..ColdCuts::default()
        });
        let tokens = vec![1, 2, 3, 4];
        let slot = kept.admit_exact_snap(&tokens, 3).unwrap().slot;
        let request = Request {
            tokens: tokens.clone(),
            ..Request::default()
        };
        if noted {
            kept.asked(slot, &request);
        }
        kept.finish_exact_snaps(slot, tokens, vec![], 4);
        let next = kept.admit_exact_snap(&[1, 2, 3, 4, 5, 6], 5).unwrap();
        assert_eq!(next.skip, 4 * usize::from(noted));
    }
}

#[test]
fn prompt_boundary_adopt() {
    let mut dense = Kept::new(2, 32).with_slack(4);
    let a = dense.admit_exact_snap(&[1, 2, 3, 4], 3).unwrap();
    assert_eq!((a.skip, a.restored), (0, None));
    dense.finish_exact_snaps(a.slot, vec![1, 2, 3, 4, 5, 6], vec![(4, 0)], 6);
    // Exact tail wins without snapshot restore.
    let a0 = dense.admit_exact_snap(&[1, 2, 3, 4, 5, 6, 7], 6).unwrap();
    assert_eq!((a0.slot, a0.skip, a0.restored), (a.slot, 6, None));
    dense.finish_exact_snaps(a0.slot, vec![1, 2, 3, 4, 5, 6, 7, 8], vec![(4, 0)], 8);
    // Diverging reply rewinds to prompt boundary within ring slack.
    let a1 = dense.admit_exact_snap(&[1, 2, 3, 4, 9, 10], 5).unwrap();
    assert_eq!((a1.slot, a1.skip, a1.restored), (a.slot, 4, Some(0)));
    // Overrunning ring slack disables prompt-boundary fallback.
    dense.finish_exact_snaps(a1.slot, vec![1, 2, 3, 4, 9, 10], vec![(4, 0)], 9);
    let miss = dense.admit_exact_snap(&[1, 2, 3, 4, 11], 4).unwrap();
    assert_eq!((miss.skip, miss.restored), (0, None));

    let mut paged = Kept::paged(2, 64, 8, 4).with_slack(4);
    let mut lanes = Lanes::new(4, 8, 2, 8);
    let p0 = paged.admit_exact_snap(&[1, 2, 3, 4, 5], 4).unwrap();
    let rows: Vec<Row> = (0..8).map(|p| row(p0.slot, p)).collect();
    paged.grow_rows(&rows, &mut lanes).unwrap();
    paged.finish_exact_snaps(p0.slot, vec![1, 2, 3, 4, 5, 6, 7, 8], vec![(5, 0)], 8);
    let p1 = paged.admit_exact_snap(&[1, 2, 3, 4, 5, 9], 5).unwrap();
    assert_eq!((p1.slot, p1.skip, p1.restored), (p0.slot, 5, Some(0)));
}

#[test]
fn periodic_rewind() {
    let mut k = Kept::new(2, 128).with_slack(6).with_rewind_stride(2);
    let short: Vec<u32> = (1..=30).collect();
    let s0 = k.admit_exact_snap(&short, 29).unwrap();
    k.finish_exact_snaps(s0.slot, (1..=32).collect(), vec![], 32);
    // Skips tiny template-only rewinds below EXACT_TAIL_SPLIT.
    assert_eq!(k.admit_exact_snap(&short, 29).unwrap().skip, 0);
    let long: Vec<u32> = (1..=70).collect();
    let a = k.admit_exact_snap(&long, 69).unwrap();
    k.finish_exact_snaps(a.slot, (1..=72).collect(), vec![], 72);
    // Aligns down to stride 2 within ring slack without snapshots.
    let h = k.admit_exact_snap(&long, 69).unwrap();
    assert_eq!((h.slot, h.skip, h.restored), (a.slot, 68, None));
    // Blocks rewind below the raised YOCO floor.
    k.finish_exact_snaps(h.slot, long.clone(), vec![], 70);
    k.set_exact_floor(h.slot, 69);
    let miss = k.admit_exact_snap(&long, 69).unwrap();
    assert_eq!((miss.skip, miss.restored), (0, None));
    // Stride 0 never rewinds without a snapshot.
    let mut off = Kept::new(2, 128).with_slack(6);
    let o = off.admit_exact_snap(&long, 69).unwrap();
    off.finish_exact_snaps(o.slot, (1..=72).collect(), vec![], 72);
    assert_eq!(off.admit_exact_snap(&long, 69).unwrap().skip, 0);
}

#[test]
fn yoco_exact_floor() {
    let (p40, p50): (Vec<u32>, Vec<u32>) = ((1..=40).collect(), (1..=50).collect());
    let mut k = Kept::new(2, 128).with_slack(6);
    k.hold_evicted();
    // Stride 0 rejects poisoned tails and skips mark eviction.
    let a = k.admit_exact_snap(&p40, 39).unwrap();
    k.finish_exact_snaps(a.slot, p40.clone(), vec![], 40);
    k.set_exact_floor(a.slot, 45);
    assert_eq!(k.admit_exact_snap(&p50, 49).unwrap().skip, 0);
    let c = k.admit_exact_snap(&[9; 20], 19).unwrap();
    assert_eq!((c.slot, k.take_evicted()), (a.slot, None));
    // Clean pre-YOCO snapshot and completed tail adopt cleanly.
    let mut s = Kept::new(2, 128).with_slack(6);
    let x = s.admit_exact_snap(&p40[..24], 23).unwrap();
    s.finish_exact_snaps(x.slot, p40[..24].to_vec(), vec![(20, 0)], 24);
    s.set_exact_floor(x.slot, 29);
    let hit = s.admit_exact_snap(&p50, 49).unwrap();
    assert_eq!((hit.slot, hit.skip, hit.restored), (x.slot, 20, Some(0)));
    s.finish_exact_snaps(hit.slot, p40.clone(), vec![], 40);
    s.set_exact_floor(hit.slot, 40);
    assert_eq!(s.admit_exact_snap(&p50, 49).unwrap().skip, 40);
    // Carried floor survives dense/paged adopt and paged fork.
    let a: Vec<u32> = (1..=300).collect();
    let c = [&a[..], &[901, 902]].concat();
    let br = [&a[..100], &[777]].concat();
    let fq = [&a[..128], &[801]].concat();
    for mode in 0u8..3 {
        let mut k = match mode {
            0 => Kept::new(2, 512).with_slack(256),
            1 => Kept::paged(2, 512, 32, 32).with_slack(256),
            _ => Kept::paged(2, 512, 32, 32),
        }
        .with_rewind_stride(4);
        let (snap, q, want) = if mode == 2 {
            (Some((128, 4)), &fq[..], 128)
        } else {
            (None, &c[..], 300)
        };
        let s0 = k.admit_exact_snap(&a, 299).unwrap();
        assert!(k.grow(s0.slot, 300).is_ok());
        k.finish_exact_snaps(s0.slot, a.clone(), snap.into_iter().collect(), 300);
        k.set_exact_floor(s0.slot, 260);
        let ad = k.admit_exact_snap(q, q.len() - 1).unwrap();
        assert_eq!((ad.skip, snap.is_some()), (want, ad.slot != s0.slot));
        assert!(k.grow(ad.slot, q.len()).is_ok());
        k.finish_exact_snaps(ad.slot, q.to_vec(), vec![], q.len());
        k.set_exact_floor(ad.slot, 0);
        assert_eq!(k.admit_exact_snap(&br, br.len() - 1).unwrap().skip, 0);
    }
}

/// Ends of pieces that read `n` rows from `skip` on.
fn cuts(n: usize, skip: usize, chunk: usize) -> Vec<usize> {
    let tail = prompt_tail_split(n, cut_start(skip, chunk), 16);
    let (mut at, mut out) = (skip, Vec::new());
    while at < n {
        at += split_len(n, at, prefill_len(n, at, chunk, true), tail);
        out.push(at);
    }
    out
}

/// Kept rows are cut as cold, for every two lengths.
#[test]
fn kept_pieces_change_no_cut() {
    let chunk = 2048;
    let cold = ColdCuts {
        chunk,
        last: 16,
        ..ColdCuts::default()
    };
    // How each count of rows was cut, by any prompt.
    let mut ways = vec![Vec::new(); 6_200];
    let mut again = 0;
    for n in 1..=6_200 {
        let all = cuts(n, 0, chunk);
        for (p, way) in ways.iter_mut().enumerate().take(n).skip(1) {
            let cut = all.contains(&p);
            assert_eq!(cold.at(p, n), cut, "{p} of {n}");
            // A paused answer's own tokens change nothing.
            let paused = ColdCuts { prompt: n, ..cold };
            assert_eq!(paused.at(p, n + 40), cut, "{p} of {n}");
            if !cut {
                continue;
            }
            let (before, after) = all.split_at(all.iter().position(|&c| c == p).unwrap() + 1);
            assert_eq!(after, cuts(n, p, chunk), "{p} of {n}");
            if way.is_empty() {
                *way = before.to_vec();
            }
            assert_eq!(way, before, "{p} of {n}");
        }
        // Forced tokens keep all cuts but the last.
        let forced = ColdCuts {
            forced: true,
            ..cold
        };
        for p in (1..n).filter(|&p| forced.at(p, n)) {
            assert!((1..40).all(|more| cuts(n + more, 0, chunk).contains(&p)));
        }
        let whole = (n - 1) / chunk * chunk;
        again += usize::from(whole > 0 && !cold.at(whole, n));
    }
    // Only 15 lengths behind each piece read it again.
    assert_eq!(again, 45);
}

/// Marks the end of an answer among the cuts.
const STEPS: usize = 1 << 20;

/// Chats on one server, and how each state was read.
struct Chats {
    kept: Kept,
    cuts: ColdCuts,
    drop: usize,
    /// Cuts behind each host snapshot, by slot and ID.
    saved: HashMap<(u32, u32), Vec<usize>>,
    /// Cuts behind each slot's last row.
    ends: Vec<Vec<usize>>,
    prompts: Vec<Vec<u32>>,
    /// Uses of rows read as cold, by turns, by others.
    seen: [usize; 3],
}

impl Chats {
    fn new((chunk, on): (usize, bool), (drop, loose): (usize, bool), slots: usize) -> Self {
        let context = 12 * 1024;
        let mut kept = Kept::paged(slots, context, 3 * context / 64, 64);
        kept.set_loose(loose);
        let cuts = ColdCuts {
            chunk: usize::from(on) * chunk,
            last: 16,
            ..ColdCuts::default()
        };
        Self {
            kept,
            cuts,
            drop,
            saved: HashMap::new(),
            ends: vec![Vec::new(); slots],
            prompts: Vec::new(),
            seen: [0; 3],
        }
    }

    /// Reads `prompt` and `forced`, answers, and gives the text.
    fn ask(
        &mut self,
        (prompt, forced): (&[u32], &[u32]),
        answer: &[u32],
        (chunk, pieces): (usize, usize),
    ) -> Vec<u32> {
        let (n, text) = (prompt.len(), [prompt, forced].concat());
        self.kept.set_cuts(ColdCuts {
            forced: !forced.is_empty(),
            ..self.cuts
        });
        let mode = (true, self.drop);
        let ad = self.kept.admit_any(prompt, n - 1, mode).unwrap();
        let request = Request {
            tokens: prompt.to_vec(),
            ..Request::default()
        };
        self.kept.asked(ad.slot, &request);
        let mut read = match ad.restored {
            Some(id) => self.saved[&(ad.source_slot, id)].clone(),
            None if ad.skip > 0 => self.ends[ad.slot as usize].clone(),
            None => Vec::new(),
        };
        assert_eq!(read.last().map_or(0, |cut| cut % STEPS), ad.skip);
        let keep = ad.keep();
        self.saved
            .retain(|at, _| at.0 != ad.slot || keep.contains(&at.1));
        let mut track = SnapTrack::adopted(ad.snaps, ad.restored);
        for end in cuts(text.len(), ad.skip, chunk).into_iter().take(pieces) {
            read.push(end);
            let id = track.pick_cut((end, text.len()), 16, false);
            self.saved.insert((ad.slot, id), read.clone());
            track.record(end, id);
        }
        let cold = cuts(text.len(), 0, chunk).starts_with(&read);
        let next = |p: &Vec<u32>| p.len() < n && prompt.starts_with(p);
        let class = match (cold, self.prompts.iter().any(next)) {
            (true, _) => 0,
            (false, true) => 1,
            (false, false) => 2,
        };
        self.seen[class] += usize::from(ad.skip > 0);
        self.prompts.push(prompt.to_vec());
        // The drafter knows one more token than there are rows.
        let end = *read.last().unwrap() % STEPS;
        let whole = end == text.len();
        let said = if whole { answer } else { &[] };
        let known = [&text[..], said, &[61]].concat();
        let rows = end + said.len();
        self.kept.grow(ad.slot, rows).unwrap();
        if !said.is_empty() {
            read.push(STEPS + rows);
        }
        self.ends[ad.slot as usize] = read;
        let key = crate::kept::text_key(&known[..rows + self.drop]);
        let snaps = track.into_snaps();
        (self.kept).finish_exact_key(ad.slot, key, snaps, (self.drop, rows));
        let held = self.kept.snap_ids(ad.slot);
        self.saved
            .retain(|at, _| at.0 != ad.slot || held.contains(&at.1));
        known[..rows].to_vec()
    }
}

/// How `asks` random prompts used kept rows.
fn chats(cuts: (usize, bool), mode: (usize, bool), slots: usize, asks: usize) -> [usize; 3] {
    let (chunk, mut state) = (cuts.0, 0x9e37_79b9_7f4a_7c15_u64 ^ asks as u64);
    let mut draw = |n: usize| {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
        (state >> 33) as usize % n
    };
    let mut chats = Chats::new(cuts, mode, slots);
    // Each text with its prompt's length.
    let mut texts: Vec<(Vec<u32>, usize)> = Vec::new();
    for _ in 0..asks {
        let near = |at: usize, by: usize| (at + by).saturating_sub(20);
        let (mut prompt, own) = match texts.len() {
            0 => (Vec::new(), 0),
            n => texts[n - 1 - draw(n.min(12))].clone(),
        };
        let keep = match draw(8) {
            0 | 1 => prompt.len(),
            2 | 3 => own,
            4 => near(own, draw(24)),
            5 => near(chunk * (1 + draw(3)), draw(40)),
            6 => draw(prompt.len() + 1),
            _ => 0,
        };
        prompt.truncate(keep);
        let more = match draw(6) {
            0 => 0,
            1 | 2 => draw(20),
            3 => near(chunk * (1 + draw(3)), draw(40)).saturating_sub(prompt.len()),
            4 => 512 - prompt.len().min(512) + draw(20),
            _ => draw(chunk + 100),
        };
        prompt.extend((0..more).map(|_| draw(50) as u32));
        prompt.resize(prompt.len().clamp(2, 4 * chunk), 7);
        let mut some = |most: usize| (0..draw(most)).map(|i| i as u32 % 50).collect::<Vec<_>>();
        let (forced, answer) = (some(40), some(90));
        let forced = if draw(5) == 0 { &forced[..] } else { &[] };
        let pieces = if draw(8) == 0 {
            1 + draw(3)
        } else {
            usize::MAX
        };
        let said = chats.ask((&prompt, forced), &answer, (chunk, pieces));
        texts.push((said, prompt.len()));
        // Host memory gives up states in its own order.
        if draw(4) == 0
            && let Some(slot) = chats.kept.drop_idle_snap()
        {
            let held = chats.kept.snap_ids(slot);
            (chats.saved).retain(|at, _| at.0 != slot || held.contains(&at.1));
        }
    }
    chats.seen
}

/// Next turns alone go on where cold reads stay whole.
#[test]
fn kept_states_read_as_cold() {
    for (chunk, slots, asks) in [(512, 8, 3_000), (2048, 6, 900)] {
        for mode in [(0, false), (1, true), (1, false)] {
            let [cold, turns, other] = chats((chunk, true), mode, slots, asks);
            assert_eq!(other, 0, "{mode:?}: {cold} as cold, {turns} turns");
            assert!(cold > asks / 10 && turns > asks / 20, "{cold} {turns}");
            // Control: without the rule others differ too.
            let [_, _, other] = chats((chunk, false), mode, slots, asks);
            assert!(other > asks / 100, "{mode:?}: {other}");
        }
    }
}
