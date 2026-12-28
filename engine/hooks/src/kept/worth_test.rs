use super::{Kept, Totals};
use crate::Request;
use tessera_engine_comm::{Reader, Writer};

const PAGE: usize = 256;
/// Opens a tool call.
const CALL: u32 = 9;

fn slots(n: usize, tool: usize) -> Kept {
    let context = 131_072;
    Kept::paged(n, context, n * context / PAGE, PAGE).with_tool_worth(tool)
}

fn ask(tokens: Vec<u32>) -> Request {
    Request {
        tokens,
        call: Some(CALL),
        ..Request::default()
    }
}

/// `rows` ids with a start that is unique to `who`.
fn text(who: u32, rows: usize) -> Vec<u32> {
    let rest = (1..rows as u32).map(|i| 10 + i % 7);
    [100 + who].into_iter().chain(rest).collect()
}

/// Starts `request`. Gives its slot and kept rows.
fn start(kept: &mut Kept, request: &Request) -> (u32, usize) {
    let prompt = &request.tokens;
    let got = kept.admit_mtp(prompt, true, true).unwrap();
    kept.asked(got.slot, request);
    (got.slot, got.skip)
}

/// Ends an answer after `rows` of `tokens`, a token ahead.
fn end(kept: &mut Kept, slot: u32, tokens: &[u32], snaps: Vec<(usize, u32)>) {
    let rows = tokens.len() - 1;
    kept.grow(slot, rows).unwrap();
    let key = tokens.iter().copied().map(u128::from).collect();
    kept.finish_exact_key(slot, key, snaps, (1, rows));
}

/// One request and its whole answer. Gives its kept rows.
fn turn(kept: &mut Kept, tokens: Vec<u32>, answer: &[u32]) -> usize {
    let request = ask(tokens);
    let (slot, skip) = start(kept, &request);
    end(kept, slot, &[&request.tokens, answer].concat(), Vec::new());
    skip
}

fn lost(kept: &Kept) -> (u64, u64) {
    let Totals { lost, reread, .. } = kept.totals();
    (lost, reread)
}

/// A conversation that waits for its tool survives short ones.
#[test]
fn tool_call_keeps_slot() {
    let long = text(0, 100_000);
    let call = [CALL, 3, 4, 2];
    let next = [&long[..], &call, &[5; 30]].concat();
    for (tool, kept_rows, gone) in [(8, 100_003, (0, 0)), (0, 0, (1, 100_003))] {
        let mut kept = slots(16, tool);
        assert_eq!(turn(&mut kept, long.clone(), &call), 0);
        for who in 1..=16 {
            assert_eq!(turn(&mut kept, text(who, 400), &[5; 100]), 0);
        }
        let skip = turn(&mut kept, next.clone(), &[5; 10]);
        assert_eq!((skip, lost(&kept)), (kept_rows, gone), "tool {tool}");
    }
}

/// Without a tool call idle time wins in the end.
#[test]
fn idle_answer_goes() {
    let mut kept = slots(2, 8);
    let old = text(0, 4_000);
    turn(&mut kept, old.clone(), &[5; 10]);
    // Each keeps 409 rows, a tenth of the first.
    let mut others = (1..).map(|who| (who, text(who, 400)));
    let kept_old = |kept: &Kept| {
        let first = |e: &super::ExactSlot| e.tail[0] == u128::from(old[0]);
        kept.exact.iter().flatten().any(first)
    };
    let mut passed = 0;
    while kept_old(&kept) {
        turn(&mut kept, others.next().unwrap().1, &[5; 10]);
        passed += 1;
    }
    assert_eq!(passed, 10);
}

/// Old turns of one talk do not push others out.
#[test]
fn old_turns_go_first() {
    let mut kept = slots(6, 8);
    let waits: Vec<_> = (1..=3).map(|who| text(who, 20_000)).collect();
    for tokens in &waits {
        turn(&mut kept, tokens.clone(), &[CALL, 2]);
    }
    let mut talk = text(0, 50_000);
    for round in 0..12 {
        let request = ask(talk.clone());
        let (slot, skip) = start(&mut kept, &request);
        // The next turn leaves out the thinking.
        let whole = [&talk[..], &[6; 50], &[CALL, 2]].concat();
        end(&mut kept, slot, &whole, vec![(talk.len() - 1, 4)]);
        assert_eq!(skip > 0, round > 0);
        talk.extend([CALL, 2, 7, 7]);
    }
    for tokens in &waits {
        let next = [&tokens[..], &[CALL, 2, 8, 8]].concat();
        assert_eq!(turn(&mut kept, next, &[5; 10]), 20_001);
    }
    assert_eq!(lost(&kept), (0, 0));
}

/// A shared beginning takes the slot that is worth least.
#[test]
fn fork_spares_worth() {
    let shared = text(0, 5_000);
    let long = [&shared[..], &[3; 3_000], &[CALL, 2]].concat();
    let next = |rows| [&shared[..], &[4; 900][..rows]].concat();
    // Rows of the other slot, and what stays afterwards.
    for (other, answer, stays) in [(1_000, 5, true), (4_000, CALL, false)] {
        let mut kept = slots(2, 8);
        let (slot, _) = start(&mut kept, &ask(long[..8_000].to_vec()));
        end(&mut kept, slot, &long, vec![(4_096, 6)]);
        turn(&mut kept, text(1, other), &[answer, 2]);
        let (fork, skip) = start(&mut kept, &ask(next(900)));
        assert_eq!((fork != slot, skip), (stays, 4_096));
        assert_eq!(kept.exact[slot as usize].is_some(), stays);
    }
}

/// A source counts its rows again after its forks go.
#[test]
fn lost_forks_count_again() {
    let mut kept = slots(4, 8);
    let base = text(0, 9_000);
    let (slot, _) = start(&mut kept, &ask(base[..8_000].to_vec()));
    end(&mut kept, slot, &base, vec![(6_144, 6), (4_096, 7)]);
    // The second fork shares fewer rows than the first.
    let forks = [6_144, 4_096].map(|at| {
        let next = [&base[..=at], &[4; 300]].concat();
        let (fork, skip) = start(&mut kept, &ask(next.clone()));
        assert_eq!(skip, at);
        end(&mut kept, fork, &next, Vec::new());
        assert_eq!(kept.own(slot, 0).rows, 8_999 - 6_144);
        fork
    });
    for (fork, rows) in forks.into_iter().zip([8_999 - 4_096, 8_999]) {
        kept.evict(fork);
        assert_eq!(kept.own(slot, 0).rows, rows);
    }
}

/// A slot whose rows the pool took goes before others.
#[test]
fn emptied_slot_goes_first() {
    let mut kept = Kept::paged(3, 8_192, 24, PAGE).with_tool_worth(8);
    let talks = [(500, 5), (3_000, CALL), (1_000, 5), (4_000, CALL)];
    let talk = |who: usize| (text(who as u32, talks[who].0), [talks[who].1, 2]);
    // The last takes the first slot, and the second's pages.
    for who in 0..4 {
        let (tokens, answer) = talk(who);
        turn(&mut kept, tokens, &answer);
    }
    turn(&mut kept, text(4, 100), &[5; 10]);
    let mut again = |who: usize| {
        let (tokens, answer) = talk(who);
        let next = [&tokens[..], &answer, &[8; 9]].concat();
        (turn(&mut kept, next, &[5; 10]), lost(&kept))
    };
    assert_eq!(again(2), (1_001, (0, 0)));
    assert_eq!(again(3), (4_001, (0, 0)));
    assert_eq!(again(1), (0, (1, 3_001)));
}

/// After a failed start on one rank, all choose alike.
#[test]
fn failed_start_changes_nothing() {
    let pool = || Kept::paged(5, 8_192, 48, PAGE).with_tool_worth(8);
    let (mut ranks, long) = ([pool(), pool()], ask(text(6, 8_000)));
    let running = ranks.each_mut().map(|kept| {
        for (who, rows) in [(1, 4_000), (2, 400), (3, 200)] {
            turn(kept, text(who, rows), &[5; 10]);
        }
        [text(4, 6_000), text(5, 50)].map(|tokens| {
            let (slot, _) = start(kept, &ask(tokens.clone()));
            kept.grow(slot, tokens.len()).unwrap();
            (slot, tokens)
        })
    });
    assert_eq!(running[0], running[1]);
    assert!(ranks[0].admit_mtp(&long.tokens, true, true).is_none());
    let slots = ranks.each_mut().map(|kept| {
        // The short answer ends first.
        for (slot, tokens) in running[0].iter().rev() {
            end(kept, *slot, tokens, Vec::new());
        }
        let (slot, _) = start(kept, &long);
        assert_eq!(slot, running[0][1].0);
        slot
    });
    assert_eq!(slots[0], slots[1]);
}

/// Four ranks with the same requests pick the same slots.
#[test]
fn ranks_pick_alike() {
    let mut ranks: Vec<Kept> = (0..4).map(|_| slots(5, 8)).collect();
    let mut talks: Vec<Vec<u32>> = (0..9).map(|who| text(who, 300)).collect();
    let mut noise = 7_u32;
    let (mut hits, mut busy) = (0, Vec::new());
    for _ in 0..400 {
        noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let pick = |n: usize| (noise >> 16) as usize % n;
        let who = pick(talks.len());
        if busy.len() == 4 || busy.iter().any(|&(w, _)| w == who) {
            let (who, slot): (usize, u32) = busy.remove(pick(busy.len()));
            let (prompt, answer) = (talks[who].len(), [[5, CALL][pick(2)], 2]);
            // The next turn leaves out the thinking.
            let whole = [&talks[who][..], &vec![6; 40 * pick(20)], &answer].concat();
            for kept in &mut ranks {
                end(kept, slot, &whole, vec![(prompt - 1, 4)]);
            }
            talks[who].extend(answer);
            talks[who].extend(vec![8; 1 + 9 * pick(40)]);
            continue;
        }
        let request = ask(talks[who].clone());
        let mut told = Writer(Vec::new());
        request.encode(&mut told);
        let started: Vec<_> = ranks
            .iter_mut()
            .map(|k| start(k, &Request::decode(&mut Reader(&told.0)).unwrap()))
            .collect();
        assert!(started.iter().all(|s| *s == started[0]), "{started:?}");
        hits += usize::from(started[0].1 > 0);
        busy.push((who, started[0].0));
    }
    eprintln!("{hits} prompts started on kept rows");
    assert!(hits > 30);
}
