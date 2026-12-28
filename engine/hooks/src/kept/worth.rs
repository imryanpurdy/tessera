//! Which free slot a new conversation takes, and its cost.

use super::{ExactSlot, KV, Kept};
use crate::Request;
use std::collections::VecDeque;

tessera_engine_settings::declare_metric!(LOST in KV = Counter "tessera:kv_lost_prompts_total", "Prompts that found their kept rows given up.");
tessera_engine_settings::declare_metric!(REREAD in KV = Counter "tessera:kv_reread_tokens_total", "Prompt rows fed again because kept ones were given up.");

/// How many dropped tails are remembered.
const GONE: usize = 64;

/// The savings of a kept tail, and its waiting time.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Worth {
    /// Rows the next turn need not feed.
    pub(crate) rows: usize,
    /// A newer slot took over its first rows.
    forked: bool,
    /// The answer called a tool, so its client comes back.
    called: bool,
    /// Prompts started before the answer ended.
    since: u64,
}

/// Ranks free slots by idle time over worth.
#[derive(Clone, Debug, Default)]
pub(crate) struct Worths {
    /// Times rows count after a tool call. 0 ignores worth.
    tool: usize,
    /// Prompts started so far.
    started: u64,
    /// Each slot's last prompt length and tool-call id.
    asked: Vec<(usize, Option<u32>)>,
    /// Dropped tails: rows and hash at each usable point.
    gone: VecDeque<Vec<(usize, u64)>>,
    pub(super) lost: u64,
    pub(super) reread: u64,
}

impl Worths {
    pub(super) fn new(slots: usize) -> Self {
        Self {
            asked: vec![(0, None); slots],
            ..Self::default()
        }
    }

    /// Whether `a` waits longer for its worth than `b`.
    fn before(&self, a: Worth, b: Worth) -> bool {
        let idle = |w: Worth| u128::from(self.started - w.since + 1);
        let times = |w: Worth| if w.called { self.tool } else { 1 };
        let worth = |w: Worth| w.rows as u128 * times(w) as u128;
        idle(a) * worth(b) > idle(b) * worth(a)
    }
}

/// `hash` after one more token key.
fn after(hash: u64, key: u128) -> u64 {
    (hash ^ (key as u64) ^ ((key >> 64) as u64)).wrapping_mul(0x0100_0000_01b3)
}

impl Kept {
    /// Counts kept rows `tool` times after a tool call.
    pub fn with_tool_worth(mut self, tool: usize) -> Self {
        self.set_tool_worth(tool);
        self
    }

    pub fn set_tool_worth(&mut self, tool: usize) {
        self.worths.tool = tool;
    }

    /// Notes which answer `slot` gives, once admitted.
    pub fn asked(&mut self, slot: u32, request: &Request) {
        self.worths.asked[slot as usize] = (request.tokens.len(), request.call);
    }

    /// Tokens of the prompt that `slot` answers, or 0.
    pub(super) fn asked_len(&self, slot: u32) -> usize {
        self.worths.asked[slot as usize].0
    }

    /// Counts one more prompt, in `slot`.
    pub(super) fn started(&mut self, slot: u32) {
        self.worths.started += 1;
        self.worths.asked[slot as usize] = (0, None);
    }

    /// The worth of `rows` that `slot` keeps of `history`.
    pub(super) fn worth(&self, slot: u32, history: &[u128], rows: usize) -> Worth {
        let (prompt, call) = self.worths.asked[slot as usize];
        let answer = history.get(prompt..).unwrap_or_default();
        Worth {
            rows,
            forked: false,
            called: call.is_some_and(|id| answer.contains(&id.into())),
            since: self.worths.started,
        }
    }

    /// The free slot a new conversation takes, unused ones first.
    pub(crate) fn pick_miss_slot(&self) -> usize {
        let unused = |&s: &u32| self.exact[s as usize].is_none();
        if let Some(idx) = self.free.iter().rposition(unused) {
            return idx;
        }
        match self.worths.tool {
            0 => 0,
            _ => self.idle_slot(self.free.len()).map_or(0, |(idx, _)| idx),
        }
    }

    /// The kept tail, but `not`, idle longest for its worth.
    fn idle_slot(&self, not: usize) -> Option<(usize, Worth)> {
        let mut best: Option<(usize, Worth)> = None;
        for (idx, &s) in self.free.iter().enumerate().filter(|f| f.0 != not) {
            let worth = self.own(s, 0);
            if best.is_none_or(|(_, b)| self.worths.before(worth, b)) {
                best = Some((idx, worth));
            }
        }
        best
    }

    /// A free slot worth less than `src`'s rows past `skip`.
    pub(super) fn pick_fork_slot(&self, src: usize, len: usize, skip: usize) -> Option<usize> {
        let kept = |s: u32| self.exact[s as usize].as_ref();
        let others = || self.free.iter().enumerate().filter(|f| f.0 != src);
        let rows = |s: u32| kept(s).map_or(0, |e| e.tail.len());
        if let Some((idx, _)) = others().find(|&(_, &s)| rows(s) == 0) {
            return Some(idx);
        }
        if self.worths.tool == 0 {
            let shortest = others().min_by_key(|&(_, &s)| rows(s));
            return shortest.filter(|&(_, &s)| rows(s) < len).map(|f| f.0);
        }
        let mut cut = self.own(self.free[src], skip);
        cut.called &= !self.is_back(self.free[src], skip);
        let idle = self.idle_slot(src);
        idle.filter(|i| self.worths.before(i.1, cut)).map(|i| i.0)
    }

    /// Worth of `slot`'s rows past `skip` and any newer slot's.
    pub(super) fn own(&self, slot: u32, skip: usize) -> Worth {
        let Some(kept) = &self.exact[slot as usize] else {
            return Worth::default();
        };
        let mut worth = kept.worth;
        let shared = match worth.forked {
            true => self.pool.shared_rows(kept.run).unwrap_or(0),
            false => 0,
        };
        worth.rows -= worth.rows.min(shared.max(skip));
        worth
    }

    /// Whether `skip` shared rows are `slot`'s next turn.
    fn is_back(&self, slot: u32, skip: usize) -> bool {
        skip + 1 >= self.worths.asked[slot as usize].0
    }

    /// Notes that another slot forked `skip` rows of `slot`.
    pub(super) fn forked(&mut self, slot: u32, skip: usize) {
        let back = self.is_back(slot, skip);
        if let Some(kept) = &mut self.exact[slot as usize] {
            kept.worth.forked = true;
            kept.worth.called &= !back;
        }
    }

    /// Remembers a dropped tail's points past `from` rows.
    pub(crate) fn lose(&mut self, tail: &ExactSlot, from: usize) {
        let rows = tail.worth.rows;
        let clean = (rows >= tail.yoco_floor).then_some(rows);
        let ends = tail.snaps.iter().map(|s| s.0).chain(clean);
        let mut ends: Vec<usize> = ends.filter(|&p| p > from && p <= tail.tail.len()).collect();
        ends.sort_unstable();
        ends.dedup();
        let (mut hash, mut at) = (0, 0);
        let mut points = Vec::with_capacity(ends.len());
        for end in ends {
            hash = tail.tail[at..end].iter().fold(hash, |h, &k| after(h, k));
            at = end;
            points.push((end, hash));
        }
        if !points.is_empty() {
            self.worths.gone.truncate(GONE - 1);
            self.worths.gone.push_front(points);
        }
    }

    /// Counts the rows past `skip` that a dropped tail had.
    pub(super) fn count_reread(&mut self, prompt: &[u128], limit: usize, skip: usize) {
        let most = limit.min(prompt.len());
        let mut points: Vec<(usize, u64, usize)> = Vec::new();
        for (at, tail) in self.worths.gone.iter().enumerate() {
            let near = tail.iter().filter(|p| p.0 > skip && p.0 <= most);
            points.extend(near.map(|&(rows, hash)| (rows, hash, at)));
        }
        points.sort_unstable();
        let (mut hash, mut fed, mut best) = (0, 0, None);
        for (rows, want, at) in points {
            hash = prompt[fed..rows].iter().fold(hash, |h, &k| after(h, k));
            fed = rows;
            if hash == want {
                best = Some((rows, at));
            }
        }
        if let Some((rows, at)) = best {
            self.worths.gone.remove(at);
            self.worths.lost += 1;
            self.worths.reread += (rows - skip) as u64;
            LOST.add(1);
            REREAD.add((rows - skip) as u64);
        }
    }
}
