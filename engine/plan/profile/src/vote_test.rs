use crate::vote::{Bound, Claim, Outcome, Unlike, Verdict, ballot, is_vote, vote};
use std::convert::Infallible;

const A: Claim = Claim { hash: 7, rows: 51 };
const B: Claim = Claim { hash: 9, rows: 52 };
const NONE: Claim = Claim { hash: 0, rows: 0 };

/// Votes as rank 0, after `data` rounds without votes.
fn verdict(bound: &mut Bound, ballots: [(Outcome, Claim); 4], data: usize) -> (Verdict, usize) {
    let mut sent = 0;
    let exchange = |mine: &[u8]| {
        sent += 1;
        let mut votes = ballots.map(|(outcome, claim)| ballot(outcome, claim).to_vec());
        votes[0] = mine.to_vec();
        if sent <= data {
            votes[3] = vec![0; 32];
        }
        Ok::<_, Infallible>(votes.to_vec())
    };
    let Ok(verdict) = vote(exchange, ballots[0].0, bound);
    (verdict, sent)
}

#[test]
fn unlike_plans_never_launch() {
    let unlike = |rank, [rows, rest]: [u32; 2]| Some(Unlike { rank, rows, rest });
    let cases = [
        ([A; 4], None),
        ([A, A, B, A], unlike(2, [52, 51])),
        ([B, A, A, A], unlike(0, [52, 51])),
        ([A, B, B, A], unlike(1, [52, 51])),
        // A rank without a new plan claims nothing.
        ([NONE, B, NONE, B], None),
        ([NONE; 4], None),
    ];
    for (claims, want) in cases {
        let ballots = claims.map(|c| (Outcome::Ready, c));
        let mut bound = Bound::to(claims[0]);
        // A vote before the launch only remembers what it found.
        assert_eq!(verdict(&mut bound, ballots, 0), (Verdict::Ready, 1));
        assert_eq!(bound.launch().err(), want, "{claims:?}");
        assert_eq!(bound.launch(), Ok(()));
        let mut bound = Bound::to(claims[0]);
        assert_eq!(bound.launch(), Ok(()));
        let after = want.map_or(Verdict::Ready, Verdict::Unlike);
        assert_eq!(verdict(&mut bound, ballots, 0), (after, 1), "{claims:?}");
    }
}

#[test]
fn worst_outcome_counts() {
    let (well, odd) = ((Outcome::Ready, A), (Outcome::Ready, B));
    let (full, lost) = ((Outcome::OverBudget, NONE), (Outcome::Failed, NONE));
    let on = |ballots, data| verdict(&mut Bound::to(A), ballots, data);
    assert_eq!(on([well, odd, full, well], 0), (Verdict::OverBudget, 1));
    assert_eq!(on([well, odd, full, lost], 0), (Verdict::Failed, 1));
    // Drains the data of a broken launch four times.
    for (data, sent) in [(1, 2), (9, 5)] {
        assert_eq!(on([well; 4], data), (Verdict::Failed, sent));
    }
    let mut vote = ballot(Outcome::Failed, A);
    assert!(is_vote(&vote) && !is_vote(&vote[..7]));
    vote[6] = 3;
    assert!(!is_vote(&vote));
}
