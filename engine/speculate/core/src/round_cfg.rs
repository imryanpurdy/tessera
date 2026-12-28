//! How a round shares its rows, drafts and launches.

use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::slot_cut;

/// Settings that shape launches, so all ranks share them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoundCfg {
    /// Rounds of more streams draft nothing, or 0.
    pub draft_users: usize,
    /// Most verify rows that prompt ends join, or 0.
    pub join_rows: usize,
    /// Most rows left for a later drafter launch.
    pub late_rows: usize,
    /// Most rows of one answer step, or 0.
    pub step_rows: usize,
    /// Most rows of one stream in it, or 0.
    pub slot_rows: usize,
    /// Which waiting prompt runs next, as `spec:prompt_order`.
    pub order: usize,
    /// Times a kept tail's rows count after a tool call.
    pub tool_worth: usize,
    /// Checks of one row a stream store the state.
    pub store_plain: bool,
    /// Finished answers keep the rows a plain server keeps.
    pub plain_tails: bool,
}

impl RoundCfg {
    pub fn read(knob: &dyn Fn(&str, &str) -> Option<usize>) -> Self {
        let on = |name| knob("spec", name).is_some_and(|v| v > 0);
        Self {
            draft_users: knob("spec", "draft_users").unwrap_or(0),
            join_rows: knob("spec", "join_rows").unwrap_or(0),
            late_rows: knob("spec", "late_rows").unwrap_or(0),
            step_rows: knob("spec", "step_rows").unwrap_or(0),
            slot_rows: knob("spec", "slot_rows").unwrap_or(0),
            order: knob("spec", "prompt_order").unwrap_or(0),
            tool_worth: knob("batch", "tool_worth").unwrap_or(0),
            store_plain: on("store_plain"),
            plain_tails: on("plain_tails"),
        }
    }

    /// Most rows of a step, and of one stream.
    pub fn step_cut(&self) -> (usize, usize) {
        (self.step_rows, self.slot_rows)
    }

    /// Most drafts a stream in a step of `streams`.
    pub fn step_drafts(&self, streams: usize) -> usize {
        match self.step_rows {
            0 => usize::MAX,
            rows => (rows / streams.max(1))
                .min(slot_cut(self.step_cut()))
                .saturating_sub(1),
        }
    }

    /// Queued tokens above which a slot launches alone.
    pub fn long_queue(&self, cap: usize, streams: usize) -> usize {
        match self.step_rows {
            0 => (cap / streams.max(1)).saturating_sub(1).max(1),
            // Bounded steps feed any queue in parts.
            _ => usize::MAX,
        }
    }

    /// Most drafts a stream in a round of `streams`.
    pub fn drafts(&self, streams: usize) -> usize {
        match self.draft_users > 0 && streams > self.draft_users {
            true => 0,
            false => usize::MAX,
        }
    }

    pub fn encode(&self, w: &mut Writer) {
        let rows = [
            self.draft_users,
            self.join_rows,
            self.late_rows,
            self.step_rows,
            self.slot_rows,
            self.order,
            self.tool_worth,
        ];
        for n in rows {
            w.u64(n as u64);
        }
        let flags = [self.store_plain, self.plain_tails];
        flags.iter().for_each(|&on| _ = w.u32(on.into()));
    }

    pub fn decode(r: &mut Reader) -> Option<Self> {
        let mut rows = || usize::try_from(r.u64()?).ok();
        let [draft_users, join_rows, late_rows] = [rows()?, rows()?, rows()?];
        let [step_rows, slot_rows, order, tool_worth] = [rows()?, rows()?, rows()?, rows()?];
        let mut on = || match r.u32()? {
            flag @ 0..=1 => Some(flag == 1),
            _ => None,
        };
        Some(Self {
            draft_users,
            join_rows,
            late_rows,
            step_rows,
            slot_rows,
            order,
            tool_worth,
            store_plain: on()?,
            plain_tails: on()?,
        })
    }
}
