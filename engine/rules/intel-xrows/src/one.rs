//! One text for launches of any shape, by arguments.

use tessera_lower::{Arg, Launch};

use crate::tile::{Entry, Kind, LANES, Mat, STEP_K, Tile, Tune};

/// Outputs one launch can write.
pub(crate) const MAX_PARTS: usize = 6;
/// Weight rows of a tile, and its strips.
pub(crate) const ROWS: usize = 8;
pub(crate) const STRIPS: usize = 12;
/// Strips of a tile left to an added product.
pub(crate) const ADDED: usize = 4;
/// Threads a group aims at, so groups fill a core.
pub(crate) const GROUP: usize = 16;

/// Local memory of a group that can hold `tiles` tiles.
pub(crate) const fn group_bytes(tiles: usize, chunks: usize) -> usize {
    if chunks <= 1 {
        tiles * ROWS * STRIPS * LANES * 4
    } else {
        (GROUP + 2 * tiles * chunks) * ROWS * LANES * 4
    }
}

/// The text's own constants, for `tiles` tiles a group.
pub(crate) fn defines(tiles: usize) -> String {
    format!("#define TILE {ROWS}\n#define STRIPS {STRIPS}\n#define HELD {tiles}\n#define TEAM 1u\n")
}

/// The text's arguments that are not operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    /// Threads a tile, 2^16 over that, tiles a group, tiles.
    pub(crate) crew: [u32; 4],
    /// Steps of K, strips, steps a strip, strips a thread.
    pub(crate) cut: [u32; 4],
    pub(crate) cut_more: [u32; 4],
    /// Bit P: matrix P is bf16. Bit 6: the added.
    pub(crate) stored: u32,
    pub(crate) cap_bits: u32,
    pub(crate) round: u32,
    /// Outputs of each matrix and its first tile.
    pub(crate) parts: [[u32; 2]; MAX_PARTS],
}

/// A launch's operands: `x`, an added pair, weights with outputs.
pub(crate) struct Operands {
    pub(crate) x: Arg,
    pub(crate) more: Option<[Arg; 2]>,
    pub(crate) parts: Vec<[Arg; 2]>,
}

impl Tile {
    /// This launch through the shared text, where the text can.
    pub(crate) fn shared(&self, tune: &Tune, mats: &[[usize; 2]]) -> Option<Self> {
        let (parts, added) = match self.entry {
            Entry::Parts { .. } => (mats, 0),
            Entry::Single { .. } => (&mats[..1], 0),
            Entry::Sum { strips, .. } => (&mats[..1], strips),
        };
        let room = if added > 0 { STRIPS - ADDED } else { STRIPS };
        let small = parts.iter().map(|m| m[0]).sum::<usize>() <= tune.one_max_n();
        let holds = self.split <= room && added <= ADDED && !self.kinds.contains(&Kind::Int4);
        if tune.one() == 0 || !small || !holds {
            return None;
        }
        let tile = Self {
            rows: ROWS,
            one: true,
            skip: mats.iter().any(|m| !(m[1] / STEP_K).is_multiple_of(2)),
            short: tune.short() != 0,
            most: tune.one_tiles(),
            ..*self
        };
        let widest = self.split.max(added);
        let tiles: usize = parts.iter().map(|m| tile.tiles_of(m[0])).sum();
        let mut teams = (1..=widest).rev().filter(|t| widest.is_multiple_of(*t));
        let team = teams.find(|t| tiles * t <= tune.one_threads()).unwrap_or(1);
        Some(Self {
            team,
            held: (GROUP / team).clamp(1, tune.one_tiles()),
            ..tile
        })
    }

    /// The same text for every shape: only its contents.
    pub(crate) fn any(&self) -> Self {
        Self {
            entry: Entry::Single { clamp: None },
            kinds: [Kind::Mxfp8; 2],
            split: 1,
            team: 1,
            held: 1,
            skip: false,
            spread: false,
            ..*self
        }
    }

    pub(crate) fn layout(&self, mats: &[Mat], cap_bits: Option<u32>) -> Layout {
        let tiles = self.tiles(mats);
        let cut = |k: usize, strips: usize| {
            let steps = k / STEP_K;
            [steps, strips, steps / strips, strips.div_ceil(self.team)].map(|v| v as u32)
        };
        let half = |m: &Mat| u32::from(m.form.name() == "bf16");
        let mut stored = (mats.iter().take(tiles.len()).enumerate())
            .map(|(i, m)| half(m) << i)
            .sum();
        let (mut cut_more, mut round) = ([0; 4], false);
        match self.entry {
            Entry::Sum { strips, round: r } => {
                (cut_more, round) = (cut(mats[1].k, strips), r);
                stored |= half(&mats[1]) << 6;
            }
            Entry::Single { clamp } => round = clamp.unwrap_or(false),
            Entry::Parts { .. } => {}
        }
        // An unreached matrix stands in for missing ones.
        let mut parts = [[mats[0].n as u32, u32::MAX]; MAX_PARTS];
        let mut first = 0;
        for (part, (mat, tiles)) in parts.iter_mut().zip(mats.iter().zip(&tiles)) {
            *part = [mat.n as u32, first as u32];
            first += tiles;
        }
        let whole = 1usize << 16;
        Layout {
            crew: [self.team, whole.div_ceil(self.team), self.held, first].map(|v| v as u32),
            cut: cut(mats[0].k, self.split),
            cut_more,
            stored,
            cap_bits: cap_bits.unwrap_or(0),
            round: u32::from(round),
            parts,
        }
    }

    /// The launch of `mats` for `m` rows.
    pub(crate) fn launch(
        &self,
        m: usize,
        mats: &[Mat],
        cap_bits: Option<u32>,
        with: Operands,
    ) -> Vec<Launch> {
        let at = self.layout(mats, cap_bits);
        let [w, out] = with.parts[0].clone();
        let more = with.more.unwrap_or([with.x.clone(), w.clone()]);
        let [x_more, w_more] = more;
        let mut args = vec![
            Arg::count(m),
            Arg::value(&at.crew),
            with.x,
            Arg::value(&at.cut),
            x_more,
            w_more,
            Arg::value(&at.cut_more),
            Arg::value(&at.stored),
            Arg::value(&at.cap_bits),
            Arg::value(&at.round),
        ];
        for (i, [n, first]) in at.parts.into_iter().enumerate() {
            let part = with.parts.get(i).cloned();
            args.extend(part.unwrap_or([w.clone(), out.clone()]));
            args.push(Arg::value(&n));
            args.extend((i > 0).then(|| Arg::value(&first)));
        }
        vec![Launch {
            args,
            shape: self.shape(mats),
        }]
    }
}
