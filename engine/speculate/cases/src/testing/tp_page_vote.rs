//! Two ranks vote on page growth.
use super::tp_kv_proto::{Link, StubPeer, hooks, two_ranks};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tessera_engine::kv::Error as KvError;
use tessera_engine_hooks::{Error, Kept, Lanes, Row};
use tessera_speculate::{BatchCore, dual_ensure_pages, dual_ensure_slot_pages};

const PAGE: usize = 16;
const CONTEXT: usize = 64;
type Table = Vec<(u32, Vec<u32>)>;
/// Page holders and rows, then the target's and drafter's tables.
type State = (u64, Table, Table);
/// Page copies launched, and this rank's votes.
type Seen = (Arc<AtomicUsize>, Arc<Mutex<Vec<usize>>>);

fn table(lanes: &Lanes) -> Table {
    let all = lanes.pending().into_iter();
    all.map(|(at, pages)| (at, pages.to_vec())).collect()
}

fn state(core: &BatchCore<'_>, peer: &StubPeer) -> State {
    let kept = core.kept.as_ref().unwrap().digest();
    (
        kept,
        table(core.target.lanes().unwrap()),
        table(&peer.lanes),
    )
}

fn lanes(pages: usize) -> Lanes {
    Lanes::new(PAGE, CONTEXT / PAGE * 2, 2, pages)
}

fn row(slot: u32, rows: usize) -> Row {
    Row {
        slot,
        token: 1,
        position: rows as u32 - 1,
    }
}

/// Runs `run` on a rank whose `pages` may become `max`.
fn on_rank<T>(
    (rank, link): (u32, Link),
    (pages, max): (usize, usize),
    bad_copy: usize,
    run: impl FnOnce(&mut BatchCore<'_>, &mut StubPeer, &Seen) -> T,
) -> T {
    let mut h = hooks(rank, link, lanes(pages), None);
    (h.max, h.bad_copy) = (max, bad_copy);
    let seen = (Arc::clone(&h.copies), Arc::clone(&h.votes));
    let mut peer = StubPeer {
        lanes: lanes(pages),
        min: 1,
        max,
        on_resize: None,
    };
    let mut core = BatchCore::new(&mut h, 2, CONTEXT, true);
    core.late_pages = true;
    run(&mut core, &mut peer, &seen)
}

/// Admits two prompts and gives them `rows` rows each.
fn admit_two(core: &mut BatchCore<'_>, peer: &mut StubPeer, rows: [usize; 2]) -> [u32; 2] {
    let kept = core.kept.as_mut().unwrap();
    let slots = [1u32, 2].map(|t| kept.admit(&[t; 4], 0).unwrap().0);
    let rows = [0, 1].map(|i| row(slots[i], rows[i]));
    dual_ensure_pages(core, peer, &rows).unwrap();
    slots
}

/// A rank short of pages undoes the growth of all.
pub fn short_rank_undoes_all() {
    // Rows held by rank and stream, then rows asked.
    let cases = [
        // Held pages suffice on one rank.
        ([20, 4], [16, 20], 30),
        // One rank takes its last free page.
        ([16, 4], [16, 20], 30),
        ([12, 20], [16, 20], 17),
    ];
    for (one, other, ask) in cases {
        for swap in [false, true] {
            for by_slot in [false, true] {
                let run = move |rank: u32, link| {
                    let held = if (rank == 0) == swap { other } else { one };
                    on_rank((rank, link), (3, 3), 0, |core, peer, (copies, _)| {
                        let [a, b] = admit_two(core, peer, held);
                        let before = state(core, peer);
                        let res = match by_slot {
                            true => dual_ensure_slot_pages(core, peer, a, ask, None),
                            false => dual_ensure_pages(core, peer, &[row(a, ask), row(b, held[1])]),
                        };
                        assert!(
                            matches!(res, Err(Error::Kept(KvError::NoRoom(_)))),
                            "{res:?}"
                        );
                        assert_eq!(state(core, peer), before);
                        assert_eq!(copies.load(Ordering::Relaxed), 0);
                        // The ranks still vote in step afterwards.
                        dual_ensure_pages(core, peer, &[row(a, held[0])]).unwrap();
                        assert_eq!(state(core, peer), before);
                    });
                };
                two_ranks(run);
            }
        }
    }
}

/// Finishes a prompt of `len` tokens and forks it twice.
fn fork_two(core: &mut BatchCore<'_>, peer: &mut StubPeer, len: u32) -> [u32; 2] {
    let prompt: Vec<u32> = (0..len).collect();
    let (slot, _) = core.kept.as_mut().unwrap().admit(&prompt, 0).unwrap();
    dual_ensure_pages(core, peer, &[row(slot, len as usize)]).unwrap();
    let kept = core.kept.as_mut().unwrap();
    kept.finish(slot, prompt.clone());
    let slots = [90, 91].map(|t| {
        let ask: Vec<u32> = prompt.iter().copied().chain([t]).collect();
        let (slot, skip) = kept.admit(&ask, len as usize).unwrap();
        assert_eq!(skip, len as usize);
        slot
    });
    let rows = slots.map(|s| row(s, len as usize));
    dual_ensure_pages(core, peer, &rows).unwrap();
    slots
}

/// One rank's failed copy leaves all ranks' pages alone.
pub fn failed_copy_undoes_all() {
    for bad_rank in [0, 1] {
        two_ranks(move |rank, link| {
            let bad = usize::from(rank == bad_rank);
            on_rank((rank, link), (8, 8), bad, |core, peer, (copies, _)| {
                let [a, b] = fork_two(core, peer, 20);
                let before = state(core, peer);
                let res = dual_ensure_pages(core, peer, &[row(a, 21), row(b, 20)]);
                assert!(res.is_err());
                assert_eq!(state(core, peer), before);
                dual_ensure_pages(core, peer, &[row(a, 21), row(b, 20)]).unwrap();
                assert_ne!(state(core, peer), before);
                assert_eq!(copies.load(Ordering::Relaxed), 2);
            });
        });
    }
}

/// A copy failing after the pool grew leaves pages alone.
pub fn late_failure_undoes_all() {
    for (fuller, late) in [(0, false), (1, false), (0, true), (1, true)] {
        two_ranks(move |rank, link| {
            // This rank copies once before, so its next copy fails.
            let full = rank == fuller;
            let bad = 2 * usize::from(full);
            on_rank((rank, link), (5, 8), bad, |core, peer, (copies, votes)| {
                core.late_pages = late;
                let [a, b] = fork_two(core, peer, 20);
                let rows = if full { 40 } else { 20 };
                dual_ensure_slot_pages(core, peer, b, rows, None).unwrap();
                let first = core.kept.as_ref().unwrap().grow_snapshot();
                let (_, target, drafter) = state(core, peer);
                votes.lock().unwrap().clear();
                let had = copies.load(Ordering::Relaxed);
                assert!(dual_ensure_slot_pages(core, peer, a, 40, None).is_err());
                let copied = copies.load(Ordering::Relaxed) - had;
                let after = state(core, peer);
                assert_eq!((after.1, after.2), (target, drafter));
                let kept = core.kept.as_mut().unwrap();
                let (now, size) = (kept.grow_snapshot(), kept.pool_pages());
                assert!(size > 5, "the pool never grew");
                kept.restore_grow(first);
                kept.expand(size);
                assert_eq!(kept.digest(), after.0);
                kept.restore_grow(now);
                // The other rank had copied before the pool grew.
                let word = votes.lock().unwrap()[0];
                assert_eq!((word, copied), if full { (3, 1) } else { (4, 2) });
                dual_ensure_slot_pages(core, peer, a, 40, None).unwrap();
                assert_eq!(core.kept.as_ref().unwrap().pages(a).unwrap().len(), 3);
            });
        });
    }
}

/// Every stream copies a shared page before it writes there.
pub fn shared_page_copies() {
    let (one, other) = two_ranks(|rank, link| {
        on_rank((rank, link), (8, 8), 0, |core, peer, (copies, _)| {
            let [a, b] = fork_two(core, peer, 20);
            let pages = |core: &BatchCore<'_>, s| {
                let kept: &Kept = core.kept.as_ref().unwrap();
                kept.pages(s).unwrap().to_vec()
            };
            let shared = pages(core, a);
            assert_eq!(pages(core, b), shared);
            let mut seen = Vec::new();
            for (slot, want) in [(a, 1), (a, 1), (b, 2), (b, 2)] {
                let rows = 21 + seen.len();
                dual_ensure_slot_pages(core, peer, slot, rows, None).unwrap();
                assert_eq!(copies.load(Ordering::Relaxed), want);
                seen.push(pages(core, slot));
            }
            // The kept prompt still holds the page both started on.
            for own in &seen {
                assert_eq!(own[0], shared[0]);
                assert_ne!(own[1], shared[1]);
            }
            assert_ne!(seen[0][1], seen[2][1]);
            assert_eq!((&seen[0], &seen[2]), (&seen[1], &seen[3]));
            state(core, peer)
        })
    });
    assert_eq!(one, other);
}

/// Rounds that keep fewer rows than raised match plain growth.
pub fn fewer_rows_kept() {
    let (one, other) = two_ranks(|rank, link| {
        on_rank((rank, link), (8, 8), 0, |core, peer, _| {
            let slots = admit_two(core, peer, [4, 9]);
            let mut plain = Kept::paged(2, CONTEXT, 8, PAGE);
            let (mut tl, mut dl) = (lanes(8), lanes(8));
            let grow = |kept: &mut Kept, tl: &mut Lanes, dl: &mut Lanes, rows: &[Row]| {
                let set = |s: u32, p: &[u32]| {
                    tl.set(s, p);
                    dl.set(s, p);
                };
                assert!(kept.grow_rows_with(rows, set).unwrap().is_empty());
            };
            tl.reset();
            dl.reset();
            for t in [1u32, 2] {
                plain.admit(&[t; 4], 0).unwrap();
            }
            let mut held = [4, 9];
            let first = [row(slots[0], held[0]), row(slots[1], held[1])];
            grow(&mut plain, &mut tl, &mut dl, &first);
            // Rounds where no stream, one or both take a page.
            let mut took = [0usize; 3];
            let mut seed = 5u64;
            loop {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let pick = (seed >> 33) as usize;
                let raise = [2 + pick % 3, 2 + pick / 3 % 3];
                if (0..2).any(|i| held[i] + raise[i] > CONTEXT) {
                    break;
                }
                let rows: Vec<Row> = (0..2)
                    .flat_map(|i| (1..=raise[i]).map(move |r| row(slots[i], held[i] + r)))
                    .collect();
                let count = |k: &Kept| slots.map(|s| k.pages(s).unwrap().len());
                let before = count(core.kept.as_ref().unwrap());
                dual_ensure_pages(core, peer, &rows).unwrap();
                grow(&mut plain, &mut tl, &mut dl, &rows);
                let after = count(core.kept.as_ref().unwrap());
                took[(0..2).filter(|&i| before[i] != after[i]).count()] += 1;
                assert_eq!(state(core, peer), (plain.digest(), table(&tl), table(&dl)));
                // The first drafts of a stream may all be refused.
                for i in 0..2 {
                    held[i] += 1 + pick / (9 + i) % raise[i];
                }
            }
            assert!(took[0] > 4 && took[1] > 0, "{took:?}");
            // An answer that ends below its raised rows.
            for (i, s) in slots.into_iter().enumerate() {
                let history = vec![7 + i as u32; held[i] - 1];
                core.kept.as_mut().unwrap().finish(s, history.clone());
                plain.finish(s, history);
            }
            assert_eq!(core.kept.as_ref().unwrap().digest(), plain.digest());
            state(core, peer)
        })
    });
    assert_eq!(one, other);
}

/// One call that asked for pages, on one rank.
#[derive(Debug, PartialEq)]
struct Call {
    /// Whether this rank could neither fail nor copy.
    room: bool,
    ok: bool,
    /// Whether its pages changed.
    took: bool,
    copies: usize,
    votes: Vec<usize>,
    after: State,
}

/// Asks for `rows` and notes what that did.
fn ask_pages(
    (core, peer): (&mut BatchCore<'_>, &mut StubPeer),
    (copies, votes): &Seen,
    rows: &[Row],
) -> Call {
    let room = core.kept.as_ref().unwrap().room_for_rows(rows);
    let (before, had) = (state(core, peer), copies.load(Ordering::Relaxed));
    votes.lock().unwrap().clear();
    let res = dual_ensure_pages(core, peer, rows);
    let full = matches!(res, Err(Error::Kept(KvError::NoRoom(_))));
    assert!(res.is_ok() || full, "{res:?}");
    let after = state(core, peer);
    Call {
        room,
        ok: res.is_ok(),
        took: after != before,
        copies: copies.load(Ordering::Relaxed) - had,
        votes: std::mem::take(&mut *votes.lock().unwrap()),
        after,
    }
}

/// Pairs of answers that share kept texts until pages end.
fn answer_pairs(
    ends: (u32, Link),
    pool: (usize, usize),
    (mut seed, fresh): (u64, usize),
    late: bool,
) -> Vec<Call> {
    let mut draw = |n: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) as usize % n
    };
    on_rank(ends, pool, 0, |core, peer, seen| {
        core.late_pages = late;
        let (mut calls, mut said, mut token) = (Vec::new(), vec![vec![0u32]], 0);
        let mut new = |n: usize| {
            token += n as u32;
            token - n as u32 + 1..=token
        };
        for _ in 0..24 {
            let mut texts = [0, 1].map(|_| {
                // The smaller pool forgets an older text first.
                let old: &Vec<u32> = &said[said.len() - 1 - draw(said.len().min(4))];
                let part = 1 + draw(old.len().min(24));
                let (part, own) = match draw(3) {
                    0 => (0, 1 + draw(fresh)),
                    _ => (part, 1 + draw(6)),
                };
                let mut text = old[..part].to_vec();
                text.extend(new(own));
                text
            });
            let slots = texts.each_ref().map(|t| {
                let kept = core.kept.as_mut().unwrap();
                kept.admit(t, t.len() - 1).map(|(slot, _)| slot)
            });
            // Every rank must take both, else neither starts.
            let fit = slots.iter().all(Option::is_some);
            let fit = core.target.sync_min(usize::from(fit)).unwrap() > 0;
            let [Some(a), Some(b)] = slots.map(|s| s.filter(|_| fit)) else {
                for slot in slots.into_iter().flatten() {
                    core.kept.as_mut().unwrap().finish(slot, Vec::new());
                }
                continue;
            };
            let slots = [a, b];
            let mut held = texts.each_ref().map(Vec::len);
            let mut raise = [0; 2];
            while (0..2).all(|i| held[i] + raise[i] <= CONTEXT) {
                let rows: Vec<Row> = (0..2)
                    .flat_map(|i| (0..=raise[i]).map(move |r| row(slots[i], held[i] + r)))
                    .collect();
                let call = ask_pages((&mut *core, &mut *peer), seen, &rows);
                let ok = call.ok;
                calls.push(call);
                if !ok {
                    break;
                }
                held = [0, 1].map(|i| held[i] + raise[i]);
                raise = [draw(12), draw(12)];
            }
            for ((slot, text), held) in slots.into_iter().zip(&mut texts).zip(held) {
                text.extend(new(held - text.len()));
                core.kept.as_mut().unwrap().finish(slot, text.clone());
            }
            said.extend(texts);
        }
        calls
    })
}

/// Growing after the vote changes neither votes nor pages.
pub fn late_growth_alike() {
    // Both take pages, one is full, one copies, both do.
    let mut cases = [0usize; 4];
    // Eight pages would hold two whole streams and share none.
    for (pools, fresh) in [
        ([(5, 5), (7, 7)], 20),
        ([(7, 7), (5, 5)], 6),
        ([(6, 6), (6, 6)], 20),
        ([(4, 7), (4, 7)], 6),
        ([(4, 7), (5, 7)], 6),
        ([(3, 7), (7, 7)], 6),
    ] {
        let grows = pools[0].1 > pools[0].0;
        for seed in 1..=8 {
            let run = |late| {
                two_ranks(move |rank, link| {
                    let pool = pools[rank as usize];
                    answer_pairs((rank, link), pool, (seed, fresh), late)
                })
            };
            let (now, before) = (run(true), run(false));
            assert_eq!(now.0.len(), before.0.len());
            let all = now.0.iter().chain(&now.1);
            for (now, before) in all.zip(before.0.iter().chain(&before.1)) {
                assert_eq!(now, before, "{pools:?}, seed {seed}");
            }
            for (a, b) in now.0.iter().zip(&now.1) {
                assert_eq!(a.ok, b.ok);
                assert!(pools[0] != pools[1] || a.after == b.after, "seed {seed}");
                assert!(a.ok || grows || !(a.took || b.took));
                let case = match (a.ok, a.room && b.room, a.room || b.room) {
                    (true, true, _) if a.took && b.took => 0,
                    (false, _, true) => 1,
                    (true, false, true) => 2,
                    (true, false, false) => 3,
                    _ => continue,
                };
                cases[case] += 1;
            }
        }
    }
    eprintln!("both take, one full, one copies, both copy or grow: {cases:?}");
    assert!(cases.iter().all(|&n| n > 5), "{cases:?}");
}
