//! Votes of all ranks on a launch, before anything crosses.

use std::cmp::Reverse;
use tessera_lower::Plan;

const HEAD: [u8; 6] = [0xFE, 0x54, 0x53, 0x56, 0x4F, 0x54];
/// Where the outcome and the claim start in a vote.
const OUTCOME: usize = HEAD.len();
const CLAIM: usize = OUTCOME + 1;
const BYTES: usize = CLAIM + 8;
/// Votes sent to drain the data of a broken launch.
const DRAINS: usize = 4;

/// How one rank's own part went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ready,
    OverBudget,
    Failed,
}

/// A rank's next exchange. Hash zero claims nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Claim {
    pub hash: u32,
    pub rows: u32,
}

impl Claim {
    /// The kinds, whole lengths and wires that cross, in order.
    pub fn of(plan: &Plan) -> Self {
        let kernels = plan.steps.iter().map(|s| &s.kernel);
        let lines = kernels.filter_map(|k| {
            let whole = k.crossing()?.len;
            Some(format!("{} {whole} {:?};", k.name(), k.wire()))
        });
        // FNV-1a, the same in every build.
        let mix = |h: u64, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        let bytes = lines.flat_map(String::into_bytes);
        let hash = bytes.fold(0xcbf2_9ce4_8422_2325, mix);
        Self {
            hash: ((hash >> 32) as u32 ^ hash as u32).max(1),
            rows: plan.batch_rows.unwrap_or(0) as u32,
        }
    }

    fn read(vote: &[u8]) -> Self {
        let word = |at: usize| u32::from_le_bytes(std::array::from_fn(|i| vote[at + i]));
        Self {
            hash: word(CLAIM),
            rows: word(CLAIM + 4),
        }
    }
}

/// A rank whose plan exchanges other data than the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unlike {
    pub rank: usize,
    pub rows: u32,
    /// Rows the plan of the rest is for.
    pub rest: u32,
}

/// The bound plan's claim and what a vote found.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bound {
    claim: Claim,
    launched: bool,
    unlike: Option<Unlike>,
}

impl Bound {
    pub fn to(claim: Claim) -> Self {
        Self {
            claim,
            ..Self::default()
        }
    }

    /// Notes a launch, unless a vote found unlike plans.
    pub fn launch(&mut self) -> Result<(), Unlike> {
        self.launched = true;
        self.unlike.take().map_or(Ok(()), Err)
    }
}

/// The result of all ranks' votes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Ready,
    /// Some rank is over its memory budget, and none failed.
    OverBudget,
    Failed,
    /// Unlike plans are already launched.
    Unlike(Unlike),
}

/// Votes over `exchange`, and claims once what `bound` exchanges.
pub fn vote<E>(
    mut exchange: impl FnMut(&[u8]) -> Result<Vec<Vec<u8>>, E>,
    outcome: Outcome,
    bound: &mut Bound,
) -> Result<Verdict, E> {
    let claim = std::mem::take(&mut bound.claim);
    let votes = exchange(&ballot(outcome, claim))?;
    if votes.iter().all(|v| is_vote(v)) {
        let odd = bound.unlike.take().or_else(|| odd(&votes));
        if let Some(unlike) = odd.filter(|_| bound.launched) {
            return Ok(Verdict::Unlike(unlike));
        }
        // Ranks may warm unlike plans, but never launch them.
        bound.unlike = odd;
        return Ok(worst(&votes));
    }
    // Data came instead, from a launch that broke here.
    for _ in 0..DRAINS {
        let votes = exchange(&ballot(Outcome::Failed, Claim::default()))?;
        if votes.iter().all(|v| is_vote(v)) {
            break;
        }
    }
    Ok(Verdict::Failed)
}

/// Whether `bytes` are a vote and no data.
pub fn is_vote(bytes: &[u8]) -> bool {
    bytes.len() == BYTES && bytes[..OUTCOME] == HEAD && bytes[OUTCOME] <= Outcome::Failed as u8
}

pub(crate) fn ballot(outcome: Outcome, claim: Claim) -> [u8; BYTES] {
    let mut out = [0; BYTES];
    out[..OUTCOME].copy_from_slice(&HEAD);
    out[OUTCOME] = outcome as u8;
    out[CLAIM..CLAIM + 4].copy_from_slice(&claim.hash.to_le_bytes());
    out[CLAIM + 4..].copy_from_slice(&claim.rows.to_le_bytes());
    out
}

fn worst(votes: &[Vec<u8>]) -> Verdict {
    let any = |outcome: Outcome| votes.iter().any(|v| v[OUTCOME] == outcome as u8);
    match (any(Outcome::Failed), any(Outcome::OverBudget)) {
        (true, _) => Verdict::Failed,
        (_, true) => Verdict::OverBudget,
        _ => Verdict::Ready,
    }
}

/// The first claim unlike the one most ranks make.
fn odd(votes: &[Vec<u8>]) -> Option<Unlike> {
    let claims: Vec<Claim> = votes.iter().map(|v| Claim::read(v)).collect();
    let made = || claims.iter().filter(|c| c.hash != 0);
    let sharing = |c: &&Claim| made().filter(|o| o.hash == c.hash).count();
    // On a tie the lowest rank counts as right.
    let rest = made().min_by_key(|c| Reverse(sharing(c)))?;
    let unlike = |c: &Claim| c.hash != 0 && c.hash != rest.hash;
    let rank = claims.iter().position(unlike)?;
    Some(Unlike {
        rank,
        rows: claims[rank].rows,
        rest: rest.rows,
    })
}
