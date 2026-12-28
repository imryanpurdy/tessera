//! Finds the first step whose bits depend on the launch.

use super::ranks::{Launch, Nano, Out, RANKS, Seen, State};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use tessera_engine_hooks::Row;
use tessera_graph::DType;

/// How far two vectors are apart.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gap {
    pub values: usize,
    pub of: usize,
    /// Largest difference over the larger magnitude.
    pub relative: f32,
}

impl Gap {
    pub(super) fn plus(self, other: Self) -> Self {
        Self {
            values: self.values + other.values,
            of: self.of + other.of,
            relative: self.relative.max(other.relative),
        }
    }

    pub(super) fn add(&mut self, a: &[f32], b: &[f32]) {
        self.of += a.len();
        for (x, y) in a.iter().zip(b) {
            if x.to_bits() != y.to_bits() {
                self.values += 1;
                let most = x.abs().max(y.abs()).max(f32::MIN_POSITIVE);
                let gap = (x - y).abs() / most;
                self.relative = self.relative.max(if gap.is_nan() { 1.0 } else { gap });
            }
        }
    }
}

/// The first step whose bits differ.
#[derive(Clone, Debug)]
pub struct Culprit {
    pub rule: String,
    pub entry: String,
    pub site: String,
    pub rank: usize,
    pub rows: usize,
    pub row: usize,
    pub gap: Gap,
    /// The one-row side's rule and entry, when they are others.
    pub other: Option<(String, String)>,
    /// Whether one row's step computes other graph nodes.
    pub moved: bool,
    /// Steps between the last equal write and this one.
    pub unseen: Vec<String>,
    /// The next steps that differ, to tell a reordered value.
    pub next: Vec<String>,
}

impl Culprit {
    /// The first `step` whose bits differ from `alone`.
    fn of(step: &Seen, alone: &Seen, gap: Gap, (rows, row): (usize, usize)) -> Self {
        let other = (alone.rule.to_owned(), alone.entry.clone());
        Self {
            rule: step.rule.into(),
            entry: step.entry.clone(),
            site: step.site.clone(),
            rank: step.rank,
            rows,
            row,
            gap,
            other: (alone.entry != step.entry).then_some(other),
            moved: false,
            unseen: Vec::new(),
            next: Vec::new(),
        }
    }
}

impl fmt::Display for Culprit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Gap {
            values,
            of,
            relative,
        } = self.gap;
        write!(
            f,
            "rule {} entry {} at {} (rank {}), {} rows, row {}: {values} of {of} values differ, \
             by up to {relative:.2e}",
            self.rule, self.entry, self.site, self.rank, self.rows, self.row
        )?;
        if let Some((rule, entry)) = &self.other {
            write!(f, "; one row runs {rule} {entry}")?;
        }
        if self.moved {
            write!(
                f,
                "; PLAN: one row splits this work between steps differently"
            )?;
        }
        if !self.unseen.is_empty() {
            write!(f, "; not compared before it: {}", self.unseen.join(", "))?;
        }
        if !self.next.is_empty() {
            write!(f, "; then {}", self.next.join(", "))?;
        }
        Ok(())
    }
}

/// Outputs by stream and position.
pub type Book = BTreeMap<(u32, u32), Cell>;

#[derive(Clone, Debug, Default)]
pub struct Cell {
    pub hidden: Option<Vec<f32>>,
    pub logits: Option<Vec<f32>>,
}

/// Files `out` of `launch` under each kept row's place.
pub fn file(book: &mut Book, launch: &Launch, out: Out) {
    let mut cell = |i: usize, fill: &dyn Fn(&mut Cell)| {
        if launch.keep[i] {
            let row = launch.rows[i];
            fill(book.entry((row.slot, row.position)).or_default());
        }
    };
    for (i, hidden) in out.hidden.iter().enumerate() {
        cell(i, &|c| c.hidden = Some(hidden.clone()));
    }
    for (&i, logits) in launch.picks.iter().zip(&out.logits) {
        cell(i as usize, &|c| c.logits = Some(logits.clone()));
    }
}

/// Gaps in the hidden rows and logits of both books.
pub fn compare(want: &Book, got: &Book) -> [Gap; 2] {
    let mut gaps = [Gap::default(); 2];
    for (place, cell) in got {
        let Some(other) = want.get(place) else {
            continue;
        };
        if let (Some(a), Some(b)) = (&other.hidden, &cell.hidden) {
            gaps[0].add(a, b);
        }
        if let (Some(a), Some(b)) = (&other.logits, &cell.logits) {
            gaps[1].add(a, b);
        }
    }
    gaps
}

/// Kept buffers whose bytes differ, with byte counts.
pub fn state_gaps(want: &State, got: &State) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for (rank, (a, b)) in want.iter().zip(got).enumerate() {
        for (at, (x, y)) in a.iter().zip(b).enumerate() {
            if x != y {
                let n = x.iter().zip(y).filter(|(p, q)| p != q).count();
                out.push((rank, at, n));
            }
        }
    }
    out
}

/// How writes of two plans pair up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pair {
    /// One graph: by the newest node a step covers.
    Node,
    /// Two graphs: by weight, else by rule and order.
    Site,
    /// Two graphs, same rows: as `Site`, by length too.
    Rows,
}

/// A site without its graph node number.
pub fn plain(site: &str) -> &str {
    site.split_once("@n").map_or(site, |(name, _)| name)
}

/// Writes by place. The last one there is the result.
pub(super) fn places(seen: &[Seen], pair: Pair) -> HashMap<String, usize> {
    let mut last = HashMap::new();
    let mut count: HashMap<String, usize> = HashMap::new();
    for (i, s) in seen.iter().enumerate() {
        let (site, mut end) = (plain(&s.site), format!("{} #{}", s.rank, s.output));
        if site.is_empty() && pair != Pair::Node {
            // A cast has no place that two graphs share.
            continue;
        }
        if pair == Pair::Rows {
            // Fused steps number their outputs in another way.
            end = format!("{} len {}", s.rank, s.floats.len());
        }
        let key = match (pair, s.covers.last(), site.split_once(':')) {
            (Pair::Node, Some(node), _) => format!("n{node} {end}"),
            (_, _, Some((_, weight))) => format!("{weight} {end}"),
            _ => {
                let name = format!("{site} {} {end}", s.rule);
                let n = count.entry(name.clone()).or_default();
                *n += 1;
                format!("{name} x{n}")
            }
        };
        last.insert(key, i);
    }
    // Repeats pair up only when both plans have as many.
    let repeats = |key: &str| key.rsplit_once(" x").and_then(|(name, _)| count.get(name));
    let keyed = |(key, i): (String, usize)| match repeats(&key) {
        Some(n) => (format!("{key} of {n}"), i),
        None => (key, i),
    };
    last.into_iter().map(keyed).collect()
}

/// `floats` as the coarser of both forms stores them.
pub(super) fn stored<'a>(floats: &'a [f32], of: &Seen, other: &Seen) -> Cow<'a, [f32]> {
    match (of.form, other.form) {
        ("f32", "bf16") => floats.iter().map(|&x| DType::Bf16.round(x)).collect(),
        _ => Cow::Borrowed(floats),
    }
}

/// The part of `step`'s rows that `row` alone also wrote.
fn part<'a>(step: &'a Seen, alone: &Seen, row: usize, filled: usize) -> Option<Option<&'a [f32]>> {
    let width = alone.floats.len();
    let held = step.floats.len() / width.max(1);
    let float = |s: &Seen| matches!(s.form, "f32" | "bf16") && !s.integer;
    let forms = alone.form == step.form || (float(alone) && float(step));
    let fits = forms && width > 0 && held * width == step.floats.len();
    // An owned value holds this rank's rows only.
    let from = match () {
        () if held == filled => 0,
        () if held * RANKS == filled => step.rank * held,
        () => return None,
    };
    let at = |row: usize| &step.floats[(row - from) * width..(row - from + 1) * width];
    fits.then(|| (from..from + held).contains(&row).then(|| at(row)))
}

/// The gap between `part` of `step` and `alone`.
pub(super) fn gap(step: &Seen, alone: &Seen, part: &[f32]) -> Gap {
    let mut gap = Gap::default();
    let (want, got) = (
        stored(&alone.floats, alone, step),
        stored(part, step, alone),
    );
    gap.add(&want, &got);
    gap
}

/// One row's writes, launched alone.
pub type Alone = (usize, Vec<Seen>);

/// Whether two kernels' values can be the same quantity.
fn alike(step: &Seen, alone: &Seen, part: &[f32]) -> bool {
    let far = |(x, y): &(&f32, &f32)| (*x - *y).abs() > 0.1 * x.abs().max(y.abs());
    let others = alone.floats.iter().zip(part).filter(far).count();
    step.entry == alone.entry || others * 2 < part.len().max(1)
}

/// A row, its write alone, and its launch's part.
pub(super) type Beside<'a> = (usize, &'a Seen, Option<&'a [f32]>);

/// Each row's write under `key`. `sure` skips the likeness check.
pub(super) fn beside<'a>(
    ones: &'a [Alone],
    known: &[HashMap<String, usize>],
    key: &str,
    (step, filled): (&'a Seen, usize),
    sure: bool,
) -> Option<Vec<Beside<'a>>> {
    let pair = |((row, seen), known): (&'a Alone, &HashMap<String, usize>)| {
        let alone = &seen[*known.get(key)?];
        let part = part(step, alone, *row, filled)?;
        let fits = sure || part.is_none_or(|p| alike(step, alone, p));
        fits.then_some((*row, alone, part))
    };
    ones.iter().zip(known).map(pair).collect()
}

/// First write of `many` that differs from its one-row launches.
pub fn first(ones: &[Alone], many: &[Seen], filled: usize, pair: Pair) -> Option<Culprit> {
    let known: Vec<_> = ones.iter().map(|(_, seen)| places(seen, pair)).collect();
    let mut order: Vec<_> = places(many, pair).into_iter().collect();
    order.sort_by_key(|&(_, i)| (many[i].at, many[i].rank, many[i].output));
    let mut unseen: Vec<Vec<String>> = vec![Vec::new(); RANKS];
    let mut found: Option<Culprit> = None;
    for (key, i) in order {
        let step = &many[i];
        let name = format!("{} at {}", step.entry, step.site);
        let Some(rows) = beside(ones, &known, &key, (step, filled), false) else {
            unseen[step.rank].push(name);
            continue;
        };
        let gap =
            |(_, alone, part): &Beside| part.map_or_else(Gap::default, |p| gap(step, alone, p));
        let gaps: Vec<Gap> = rows.iter().map(gap).collect();
        let Some(at) = gaps.iter().position(|g| g.values > 0) else {
            unseen[step.rank].clear();
            continue;
        };
        if let Some(first) = &mut found {
            let new = first.entry != step.entry || first.site != step.site;
            if new && !first.next.contains(&name) {
                first.next.push(name);
            }
            if first.next.len() == 3 {
                break;
            }
            continue;
        }
        let (row, alone, _) = rows[at];
        let gap = gaps.into_iter().fold(Gap::default(), Gap::plus);
        let mut culprit = Culprit::of(step, alone, gap, (filled, row));
        culprit.moved = pair == Pair::Node && alone.covers != step.covers;
        culprit.unseen = std::mem::take(&mut unseen[step.rank]);
        found = Some(culprit);
    }
    found
}

/// Kept rows of `launches` launched alone, in stream order.
pub fn alone(launches: &[Launch]) -> Vec<Launch> {
    let kept = launches.iter().flat_map(|l| l.kept().map(|(_, r)| r));
    let mut rows: Vec<Row> = kept.collect();
    rows.sort_by_key(|r| (r.slot, r.position));
    let one = |r| Launch::all(vec![r], false);
    rows.into_iter().map(one).collect()
}

/// Traces `launch` against its rows alone, from one state.
pub fn trace(nano: &mut Nano, launch: &Launch, start: &[(u32, State)]) -> Option<Culprit> {
    let put = |nano: &mut Nano| {
        for (slot, state) in start {
            nano.restore(*slot, state);
        }
    };
    put(nano);
    let mut ones = Vec::new();
    for (i, row) in launch.kept() {
        let mut seen = Vec::new();
        nano.launch(&Launch::all(vec![row], false), Some(&mut seen));
        ones.push((i, seen));
    }
    // Rows past the kept ones hold wrong drafts.
    let upto = |slot: u32| {
        let rows = launch.kept().filter(|(_, r)| r.slot == slot);
        rows.map(|(_, r)| r.position as usize + 1).max()
    };
    let slots = start.iter().filter_map(|(s, _)| Some((*s, upto(*s)?)));
    let slots: Vec<(u32, usize)> = slots.collect();
    let kept = |nano: &Nano| slots.iter().map(|&(s, n)| nano.state_upto(s, n)).collect();
    let want: Vec<State> = kept(nano);
    put(nano);
    let mut many = Vec::new();
    nano.launch(launch, Some(&mut many));
    let (filled, pair) = (nano.filled(launch), nano.pair(launch));
    let found = first(&ones, &many, filled, pair);
    let got: Vec<State> = kept(nano);
    found.or_else(|| {
        let mut all = slots.iter().zip(want.iter().zip(&got));
        all.find_map(|(&(slot, _), (want, got))| kept_culprit(nano, slot, (want, got), launch))
    })
}

/// The first kept buffer of `slot` that differs.
fn kept_culprit(
    nano: &Nano,
    slot: u32,
    (want, got): (&State, &State),
    launch: &Launch,
) -> Option<Culprit> {
    let gaps = state_gaps(want, got);
    let &(rank, at, values) = gaps.first()?;
    Some(Culprit {
        rule: nano.kept_rule(at),
        entry: format!("kept buffer {at}"),
        site: format!("stream {slot}, {} kept buffers differ", gaps.len()),
        rank,
        rows: nano.filled(launch),
        row: launch.rows.len() - 1,
        gap: Gap {
            values,
            of: want[rank][at].len(),
            relative: f32::NAN,
        },
        other: None,
        moved: false,
        unseen: Vec::new(),
        next: Vec::new(),
    })
}
