//! Four ranks of one step graph on one device.

use super::blame::Pair;
use super::model::{Spec, embedding};
use super::rules::hidden;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;
use tessera_engine_comm::{gathered, gathered_rows, summed};
use tessera_engine_forward::owned::{Ranked, stage_ranked, vary};
use tessera_engine_forward::probe::{FIRST, launch_of};
use tessera_engine_forward::variants::{
    Buckets, Variant, Variants, buckets, graph_row_cap, pick_graph,
};
use tessera_engine_hooks::{Place, Row, own_whole, resolve_engine, stored_device};
use tessera_graph::DimName::{self, Context, Segments};
use tessera_graph::{DType, Graph, Role};
use tessera_graph_passes::coalesce_moe_sums;
use tessera_lower::kernels::{AllGather, GatherRows, ReduceScatter};
use tessera_lower::{COMMIT, Cache, Device, Knobs, PEEK, Plan, Recipe, Slot, Step, Wants};
use tessera_mem::{Tensor, View};
use tessera_run::rank::wire;
use tessera_run::{Run, open};

pub const RANKS: usize = 4;

/// One launch: its rows, picks and mode.
#[derive(Clone, Debug)]
pub struct Launch {
    pub rows: Vec<Row>,
    pub picks: Vec<u32>,
    /// Whether state waits in a spare for a commit.
    pub verify: bool,
    /// Rows whose state stays. The others are wrong drafts.
    pub keep: Vec<bool>,
}

impl Launch {
    /// Rows that all pick.
    pub fn all(rows: Vec<Row>, verify: bool) -> Self {
        let picks = (0..rows.len() as u32).collect();
        let keep = vec![true; rows.len()];
        Self {
            rows,
            picks,
            verify,
            keep,
        }
    }

    /// A prompt piece. Its last row picks.
    pub fn piece(rows: Vec<Row>) -> Self {
        let mut launch = Self::all(rows, false);
        launch.picks = vec![launch.rows.len() as u32 - 1];
        launch
    }

    /// Whether the server computes its picked row apart from taps.
    pub fn apart(&self) -> bool {
        !self.verify && self.picks.len() < self.rows.len()
    }

    /// Kept rows with their places in the launch.
    pub fn kept(&self) -> impl Iterator<Item = (usize, Row)> + '_ {
        let rows = self.rows.iter().copied().enumerate();
        rows.filter(|&(i, _)| self.keep[i])
    }
}

/// One launch's results, a vector per row or pick.
#[derive(Clone, Debug, Default)]
pub struct Out {
    pub hidden: Vec<Vec<f32>>,
    pub logits: Vec<Vec<f32>>,
}

/// Stored bytes of one stream: per rank, per kept buffer.
pub type State = Vec<Vec<Vec<u8>>>;

/// One slot, read back right after its step.
#[derive(Clone, Debug)]
pub struct Seen {
    pub rank: usize,
    /// Sum segment, then step index.
    pub at: (usize, usize),
    pub rule: &'static str,
    pub entry: String,
    pub site: String,
    /// Graph nodes the step computes, in order.
    pub covers: Vec<u32>,
    pub output: usize,
    pub form: &'static str,
    /// Whether `floats` holds the bits of integers.
    pub integer: bool,
    /// Whether anything reads these values later.
    pub read: bool,
    pub floats: Vec<f32>,
}

/// A change of an input's last row.
#[derive(Clone, Copy, Debug)]
pub enum Fault {
    /// Other signs and another order, also for a choice.
    Turned(usize),
    /// Far higher or lower values.
    Moved(usize, f32),
    /// The first row's numbers, which stay inside every buffer.
    Copied(usize),
}

impl Fault {
    fn apply(self, floats: &mut [f32]) {
        let (Self::Turned(filled) | Self::Moved(filled, _) | Self::Copied(filled)) = self;
        let width = floats.len() / filled;
        let last = width * (filled - 1);
        let turn = |x: f32| if x.is_finite() { 1.0 - 3.0 * x } else { 1.0 };
        match self {
            Self::Turned(_) => floats[last..].iter_mut().for_each(|x| *x = turn(*x)),
            Self::Moved(_, by) => floats[last..].iter_mut().for_each(|x| *x += by),
            Self::Copied(_) => floats.copy_within(..width, last),
        }
    }
}

/// Looks at every write of a launch.
pub trait Watch {
    /// Whether steps run one by one, each write read back.
    fn single(&self) -> bool {
        true
    }

    /// The input of `step` that gets a fault.
    fn spoils(&mut self, _rank: usize, _step: usize) -> Option<(Slot, Fault)> {
        None
    }

    /// Whether the next write may stay unread.
    fn skips(&self) -> bool {
        false
    }

    /// Takes one write. Values it returns replace that write.
    fn wrote(&mut self, seen: Seen) -> Option<Vec<f32>>;
}

impl Watch for Vec<Seen> {
    fn wrote(&mut self, seen: Seen) -> Option<Vec<f32>> {
        self.push(seen);
        None
    }
}

/// Lets steps run together, unseen.
struct Nobody;

impl Watch for Nobody {
    fn single(&self) -> bool {
        false
    }

    fn wrote(&mut self, _: Seen) -> Option<Vec<f32>> {
        None
    }
}

/// A rank's graph with merged and single sums.
pub struct Cut {
    pub base: Graph,
    pub source: Graph,
    pub device: Device,
}

/// Cuts `whole` for `rank` as the server does.
pub fn cut(whole: &Graph, recipe: &Recipe, device: Device, rank: usize, gpu: bool) -> Cut {
    let place = place(rank, gpu);
    let source = place
        .split(whole, (&recipe.pins, &recipe.sums, &device))
        .expect("a split graph");
    Cut {
        base: coalesce_moe_sums(&source, RANKS),
        source,
        device: place.device(device),
    }
}

fn place(rank: usize, gpu: bool) -> Place {
    let place = Place::mesh(RANKS, Vec::new(), gpu).with_moe_tp(true);
    let mut place = place.with_wire(Some(DType::Bf16));
    place.rank = rank as u32;
    place
}

/// Launch sizes with padded row and pick counts.
pub type Sized = (Vec<(DimName, u64)>, [usize; 2]);

/// Sizes of `launch` in a room of slots and context.
pub fn sizes(launch: &Launch, [slots, context]: [usize; 2], by: Buckets) -> Sized {
    let (mut sizes, counts) = launch_of(&launch.rows, &launch.picks, slots, context, by);
    if launch.verify {
        sizes.push((PEEK, 1));
    }
    (sizes, counts)
}

/// Every output a test reads.
pub fn wants(g: &Graph, tapped: bool) -> Wants {
    let roles = [Role::Tokens, Role::Logits, Role::Taps];
    Wants::roles(g, 0, &roles[..2 + usize::from(tapped)])
}

/// Lowers `launch`. True when no owned-row graph was taken.
pub fn planned(cut: &Cut, launch: &Launch, room: [usize; 2], tapped: bool) -> (Plan, bool) {
    let (own, half) = cut.device.knobs.rank_thresholds(&cut.device.platform.arch);
    let whole = own_whole(&cut.device.knobs, &cut.device.platform.arch);
    let [owned, split, both] = vary(&cut.source, 0, (Some(own), Some(half), Some(whole)));
    let by = buckets(&cut.device, room[0] * room[1]);
    let (mut sizes, [filled, _]) = sizes(launch, room, by);
    let graphs = (&cut.base, &owned, &split, &both);
    let g = pick_graph(graphs, &cut.device, !launch.verify, filled, &mut sizes);
    let first = launch_of(&FIRST, &[0], room[0], room[1], Buckets::PLAIN).0;
    let device = resolve_engine(&cut.device, &cut.base, 0, &first).expect("a device");
    let upto = &[Context, Segments];
    let mut cache = Cache::default();
    let plan = cache.wanting(g, 0, wants(g, tapped), &sizes, upto, &device);
    let (plan, _) = plan.unwrap_or_else(|e| panic!("{filled} rows: {e}"));
    (plan.clone(), std::ptr::eq(g, &cut.base))
}

/// Every graph a launch may run, as in the engine.
struct Forms {
    graph: Graph,
    ranked: Ranked,
    /// For prompt ends of the drafting server.
    apart: Option<(Graph, [Variant; 3])>,
}

impl Forms {
    fn new(
        spec: &Spec,
        recipe: &Recipe,
        tapped: bool,
        device: &Device,
        own: (Graph, Ranked),
    ) -> Self {
        let (graph, ranked) = own;
        let least = |v: &Variant| v.as_ref().map(|v| v.min);
        let choice = (least(&ranked.owned), least(&ranked.split), ranked.whole);
        let apart = tapped.then(|| {
            let cut = cut(&spec.apart(), recipe, device.clone(), 0, spec.card);
            let forms = vary(&cut.source, 0, choice);
            (cut.base, forms)
        });
        Self {
            graph,
            ranked,
            apart,
        }
    }

    /// The graphs `launch` picks from.
    fn of(&self, launch: &Launch) -> Variants<'_> {
        let r = &self.ranked;
        match self.apart.as_ref().filter(|_| launch.apart()) {
            Some((base, [owned, split, both])) => (base, owned, split, both),
            None => (&self.graph, &r.owned, &r.split, &r.split_owned),
        }
    }
}

/// Four runners, their plans and the graphs they share.
pub struct Nano {
    pub runs: Vec<Box<dyn Run>>,
    pub tapped: bool,
    forms: Forms,
    devices: Vec<Device>,
    /// The knobs every rank opened with.
    own: Vec<Knobs>,
    caches: Vec<Cache>,
    slots: usize,
    context: usize,
    pub hidden: usize,
    vocab: usize,
    embeds: HashMap<u32, Vec<f32>>,
    /// Seconds spent lowering, binding plans, launching, on rank 0.
    pub took: [f64; 4],
    /// Plans whose rules were printed.
    told: BTreeSet<u64>,
}

/// Puts `knobs` over each device's `own`, not over earlier ones.
pub fn retune(devices: &mut [Device], own: &[Knobs], knobs: &[String]) {
    for (device, own) in devices.iter_mut().zip(own) {
        device.knobs = own.clone();
        for knob in knobs {
            device.knobs.parse(knob).expect("a known knob");
        }
    }
}

impl Nano {
    /// Opens and loads every rank.
    pub fn open(spec: &Spec, tapped: bool, knobs: &str) -> Self {
        let clock = Instant::now();
        let whole = spec.graph(tapped);
        let recipe = spec.recipe(&whole, knobs);
        let (mut runs, mut devices) = (Vec::new(), Vec::new());
        let mut first = None;
        for rank in 0..RANKS {
            let (run, device, graphs) = open_rank(spec, &whole, &recipe, rank);
            runs.push(run);
            devices.push(device);
            first.get_or_insert(graphs);
        }
        println!(
            "NANO | {RANKS} ranks planned in {:.1} s",
            clock.elapsed().as_secs_f64()
        );
        let own = first.expect("a rank");
        let forms = Forms::new(spec, &recipe, tapped, &devices[0], own);
        let mut nano = Self {
            runs,
            tapped,
            forms,
            own: devices.iter().map(|device| device.knobs.clone()).collect(),
            devices,
            caches: (0..RANKS).map(|_| Cache::default()).collect(),
            slots: spec.slots as usize,
            context: spec.context as usize,
            hidden: spec.config(tapped).stack.hidden as usize,
            vocab: spec.vocab as usize,
            embeds: HashMap::new(),
            took: [0.0; 4],
            told: BTreeSet::new(),
        };
        nano.load(spec, &whole);
        println!(
            "NANO | weights loaded at {:.1} s",
            clock.elapsed().as_secs_f64()
        );
        nano
    }

    fn load(&mut self, spec: &Spec, whole: &Graph) {
        for at in 0..whole.weights.len() {
            let weight = spec.weight(whole, at);
            for run in &mut self.runs {
                run.load_weight(at as u32, &weight)
                    .expect("a loaded weight");
            }
        }
        for run in &mut self.runs {
            run.mark_weights_loaded();
        }
    }

    /// Runs `launch`, and records every write when `seen` is given.
    pub fn launch(&mut self, launch: &Launch, seen: Option<&mut Vec<Seen>>) -> Out {
        match seen {
            Some(seen) => self.watched(launch, seen),
            None => self.watched(launch, &mut Nobody),
        }
    }

    /// Runs `launch` under the eyes of `watch`.
    pub fn watched(&mut self, launch: &Launch, watch: &mut dyn Watch) -> Out {
        let filled = self.prepare(launch);
        let start = Instant::now();
        let forward = self.runs[0].plan().forward();
        self.steps(forward, watch);
        let out = self.outputs(launch);
        if launch.verify {
            self.commit(launch, filled);
        }
        self.took[2] += start.elapsed().as_secs_f64();
        out
    }

    fn sized(&self, launch: &Launch) -> Sized {
        let cap = graph_row_cap(&self.forms.graph, self.slots, self.context, 0);
        let room = [self.slots, self.context];
        sizes(launch, room, buckets(&self.devices[0], cap))
    }

    /// Rows `launch` is padded to.
    pub fn filled(&self, launch: &Launch) -> usize {
        self.sized(launch).1[0]
    }

    /// How `launch`'s writes pair with one-row launches'.
    pub fn pair(&self, launch: &Launch) -> Pair {
        let (mut sizes, [filled, _]) = self.sized(launch);
        let graphs = self.forms.of(launch);
        let g = pick_graph(graphs, &self.devices[0], !launch.verify, filled, &mut sizes);
        match std::ptr::eq(g, &self.forms.graph) {
            true => Pair::Node,
            false => Pair::Site,
        }
    }

    /// Plans, binds and feeds every rank. Returns the padded rows.
    fn prepare(&mut self, launch: &Launch) -> usize {
        let (mut sizes, [filled, wanted]) = self.sized(launch);
        let graphs = self.forms.of(launch);
        let g = pick_graph(graphs, &self.devices[0], !launch.verify, filled, &mut sizes);
        let wants = wants(g, self.tapped);
        let start = Instant::now();
        let mut plans = Vec::new();
        for (cache, device) in self.caches.iter_mut().zip(&self.devices) {
            let upto = &[Context, Segments];
            let plan = cache.wanting_shared(g, 0, wants, &sizes, upto, device);
            plans.push(plan.unwrap_or_else(|e| panic!("{filled} rows: {e}")));
        }
        self.took[0] += start.elapsed().as_secs_f64();
        if self.told.insert(plans[0].0.id) {
            let mode = if launch.verify { "verify" } else { "step" };
            println!("NANO | {mode} of {filled} rows runs {}", rules(&plans[0].0));
        }
        let start = Instant::now();
        let feeds = self.feeds(launch, filled, wanted);
        let views: Vec<View> = feeds.iter().map(Tensor::view).collect();
        for (run, (plan, bound)) in self.runs.iter_mut().zip(plans) {
            run.replan_shared(Arc::clone(&plan)).expect("a bound plan");
            pages(&mut **run, &plan);
            run.bind_all(&bound);
            run.feed(&views).expect("fed inputs");
        }
        self.took[1] += start.elapsed().as_secs_f64();
        filled
    }

    fn feeds(&mut self, launch: &Launch, filled: usize, wanted: usize) -> Vec<Tensor> {
        let row = |i: usize| launch.rows[i.min(launch.rows.len() - 1)];
        let column = |of: fn(Row) -> u32| {
            Tensor::u32(vec![filled], (0..filled).map(|i| of(row(i))).collect())
        };
        let (hidden, vocab) = (self.hidden, self.vocab);
        let ports = self.forms.graph.entries[0].inputs.clone();
        let mut out = Vec::new();
        for port in ports {
            out.push(match port.role {
                Role::Tokens => column(|r| r.token),
                Role::Positions => column(|r| r.position),
                Role::Slots => column(|r| r.slot),
                Role::Picks => {
                    let last = *launch.picks.last().expect("a pick");
                    let picks = launch.picks.iter().copied().chain(std::iter::repeat(last));
                    Tensor::u32(vec![wanted], picks.take(wanted).collect())
                }
                Role::Allowed => {
                    let words = vocab.div_ceil(32);
                    Tensor::u32(vec![wanted, words], vec![u32::MAX; wanted * words])
                }
                Role::Ple => {
                    let mut all = Vec::with_capacity(filled * hidden);
                    for i in 0..filled {
                        let token = row(i).token;
                        let make = || embedding(token, hidden);
                        all.extend_from_slice(self.embeds.entry(token).or_insert_with(make));
                    }
                    Tensor::f32(vec![filled, hidden], all)
                }
                role => panic!("no feed for {role:?}"),
            });
        }
        out
    }

    /// Runs `range` on every rank, summing between segments.
    fn steps(&mut self, range: Range<usize>, watch: &mut dyn Watch) {
        let sums: Vec<Vec<usize>> = self.runs.iter().map(|r| sums(r.plan())).collect();
        let mut from = [range.start; RANKS];
        for part in 0..=sums[0].len() {
            for rank in 0..RANKS {
                let to = sums[rank].get(part).copied();
                let to = to.unwrap_or(self.runs[rank].plan().forward().end);
                self.span(rank, from[rank]..to, part, watch);
                from[rank] = to + 1;
            }
            if part == sums[0].len() {
                break;
            }
            let at: Vec<usize> = sums.iter().map(|s| s[part]).collect();
            self.cross(&at);
            if watch.single() {
                for (rank, &step) in at.iter().enumerate() {
                    self.record(rank, (part, step), watch);
                }
            }
        }
    }

    /// Submits `steps` at once, or singly to record them.
    fn span(&mut self, rank: usize, steps: Range<usize>, part: usize, watch: &mut dyn Watch) {
        if !watch.single() {
            let start = Instant::now();
            self.runs[rank].submit(steps).expect("steps that run");
            if rank == 0 {
                self.took[3] += start.elapsed().as_secs_f64();
            }
            return;
        }
        for step in steps {
            let spoilt = watch.spoils(rank, step);
            let spoilt = spoilt.map(|(slot, fault)| (slot, self.spoil(rank, slot, fault)));
            self.runs[rank]
                .submit(step..step + 1)
                .expect("a step that runs");
            // A step that works in place has written there.
            let plan = self.runs[rank].plan();
            let back = spoilt.filter(|(slot, _)| !writes(&plan.steps[step], slot));
            if let Some((slot, was)) = back {
                let put = self.runs[rank].write(slot, was.view());
                put.expect("the input's own values");
            }
            self.record(rank, (part, step), watch);
        }
    }

    /// Reads back what step `at` of `rank` wrote.
    fn record(&mut self, rank: usize, at: (usize, usize), watch: &mut dyn Watch) {
        if watch.skips() {
            return;
        }
        let run = &mut self.runs[rank];
        let step = run.plan().steps[at.1].clone();
        for (output, &slot) in [&step.write].into_iter().chain(&step.also).enumerate() {
            if slot.len == 0 || is_kept(run.plan(), slot) {
                continue;
            }
            // A joined sum splits each row in two.
            let joined = step.kernel.crosses() && slot.dims == 1;
            let read = || values(&**run, slot);
            let (floats, integer) = if joined { Default::default() } else { read() };
            let read = reader(run.plan(), at.1, slot).is_some();
            let better = watch.wrote(Seen {
                read,
                rank,
                at,
                rule: step.rule,
                entry: entry(&step),
                site: step.site.clone().unwrap_or_default(),
                covers: covers(&step),
                output,
                form: slot.form.name(),
                integer,
                floats,
            });
            if let Some(floats) = better {
                let put = run.write(slot, tensor(floats, integer).view());
                put.expect("a mended write");
            }
        }
    }

    /// Inputs of `filled` rows, and whether they are floats.
    pub fn inputs(&self, (rank, step): (usize, usize), filled: usize) -> Vec<(Slot, bool)> {
        let plan = self.runs[rank].plan();
        let fits = |s: &&Slot| {
            let weight = plan.weights.iter().any(|w| meet(&w.slot, s));
            let rows = s.len >= filled && s.len.is_multiple_of(filled);
            rows && !weight && !is_kept(plan, **s)
        };
        // This table of numbers is stored as floats.
        let table = |s: &Slot| {
            let maker = plan.steps[..step].iter().rev().find(|m| writes(m, s));
            maker.is_some_and(|m| entry(m) == "intel_delta_hh_fours")
        };
        let float = |s: &Slot| matches!(s.form.name(), "f32" | "bf16") && !table(s);
        let reads = plan.steps[step].reads.iter().filter(fits);
        let mut inputs: Vec<(Slot, bool)> = reads.map(|s| (*s, float(s))).collect();
        inputs.sort_by_key(|(_, float)| !float);
        inputs
    }

    /// Where rank 0's `step` runs, and what it reads.
    pub fn place(&self, step: usize) -> String {
        let plan = self.runs[0].plan();
        let step = &plan.steps[step];
        let read = |s: &Slot| {
            let kind = match () {
                () if plan.weights.iter().any(|w| meet(&w.slot, s)) => "weight",
                () if is_kept(plan, *s) => "kept",
                () => s.form.name(),
            };
            format!("{kind} {}", s.len)
        };
        let reads: Vec<String> = step.reads.iter().map(read).collect();
        let site = step.site.as_deref().unwrap_or("no site");
        format!("{site} reads {}", reads.join(", "))
    }

    /// Plants `fault` in an input. Returns its old values.
    fn spoil(&mut self, rank: usize, slot: Slot, fault: Fault) -> Tensor {
        let run = &mut self.runs[rank];
        let (was, integer) = values(&**run, slot);
        let mut now = was.clone();
        fault.apply(&mut now);
        run.write(slot, tensor(now, integer).view())
            .expect("a changed input");
        tensor(was, integer)
    }

    /// Joins or adds the parts of one crossing step.
    fn cross(&mut self, at: &[usize]) {
        let step = |runs: &[Box<dyn Run>], r: usize| runs[r].plan().steps[at[r]].clone();
        let first = step(&self.runs, 0);
        let read = |r: usize| self.runs[r].read(step(&self.runs, r).reads[0]);
        let parts: Vec<Tensor> = (0..RANKS).map(|r| read(r).expect("a part")).collect();
        let bytes: Vec<&[u8]> = parts.iter().map(Tensor::bytes).collect();
        let dtype = parts[0].dtype();
        let whole = match first.kernel.name() {
            AllGather::NAME => {
                let joined = gathered(&bytes, first.kernel.sizes()[0]);
                Tensor::from_bytes(vec![first.write.len], dtype, &joined)
            }
            GatherRows::NAME => {
                Tensor::from_bytes(vec![first.write.len], dtype, &gathered_rows(&bytes))
            }
            _ => {
                let wire = wire(&first);
                let floats = parts.iter().map(|p| p.floats().expect("floats"));
                let sum = summed(floats, |x| wire.round(x));
                Tensor::f32(vec![sum.len()], sum)
            }
        };
        for r in 0..RANKS {
            let step = step(&self.runs, r);
            let part = match step.kernel.name() {
                ReduceScatter::NAME => {
                    let from = step.kernel.sizes()[0];
                    let sum = &whole.floats().expect("floats")[from..from + step.write.len];
                    Tensor::f32(vec![sum.len()], sum.to_vec())
                }
                _ => whole.clone(),
            };
            let write = self.runs[r].write(step.write, part.view());
            write.expect("a written sum");
        }
    }

    /// The last launch's hidden rows and logits.
    fn outputs(&self, launch: &Launch) -> Out {
        let entry = &self.forms.graph.entries[0];
        let roles = entry.outputs.iter().map(|o| o.role);
        let read: Vec<Role> = roles
            .filter(|r| matches!(r, Role::Tokens | Role::Logits) || (*r == Role::Taps))
            .collect();
        let mut out = Out::default();
        for (i, role) in read.into_iter().enumerate() {
            let get = |run: &dyn Run| values(run, run.plan().outputs[i].slot).0;
            let (count, width) = match role {
                Role::Logits => (launch.picks.len(), self.vocab),
                Role::Taps => (launch.rows.len(), self.hidden),
                _ => continue,
            };
            let first = get(&*self.runs[0]);
            let others = self.runs.iter().enumerate().skip(1);
            for (rank, _) in others.filter(|(_, run)| !same(&first, &get(&***run))) {
                println!("NANO | ranks 0 and {rank} disagree on {role:?}");
            }
            let rows = first.chunks_exact(width).take(count).map(<[f32]>::to_vec);
            match role {
                Role::Logits => out.logits = rows.collect(),
                _ => out.hidden = rows.collect(),
            }
        }
        out
    }

    /// Commits the kept rows as the engine does.
    fn commit(&mut self, launch: &Launch, filled: usize) {
        let (rows, keep) = (&launch.rows, &launch.keep);
        let whole = rows.iter().all(|r| r.slot == 0) && keep.iter().all(|&k| k);
        let ports = &self.forms.graph.entries[0].inputs;
        let port = ports.iter().position(|p| p.role == Role::Slots);
        for run in &mut self.runs {
            let plan = run.plan();
            let (commit, promote) = (plan.commit(), plan.promote());
            if commit.is_empty() {
                continue;
            }
            if whole && promote.len() == commit.len() {
                run.bind(COMMIT, rows.len() as u32);
                run.submit(promote).expect("a promotion");
                continue;
            }
            let slots = plan.inputs[port.expect("a slot port")];
            let slot = |i: usize| match rows.get(i) {
                Some(row) if keep[i] => row.slot,
                _ => u32::MAX,
            };
            let bytes: Vec<u8> = (0..filled).flat_map(|i| slot(i).to_le_bytes()).collect();
            let held = run.held_mut();
            held.upload_at(slots, 0, &bytes).expect("masked slots");
            run.bind(COMMIT, filled as u32);
            run.submit(commit).expect("a commit");
        }
    }

    /// Runs every rank with these knobs over its own.
    pub fn tune(&mut self, knobs: Option<&str>) {
        for (run, device) in self.runs.iter_mut().zip(&self.devices) {
            let mut all = device.knobs.clone();
            let each = knobs.into_iter().flat_map(|k| k.split(','));
            for knob in each.filter(|k| !k.is_empty()) {
                all.parse(knob).expect("a known knob");
            }
            run.knobs(&all, &device.platform.arch);
        }
    }

    /// Plans every rank anew with `knobs` over its own.
    pub fn replan(&mut self, knobs: &[String]) {
        retune(&mut self.devices, &self.own, knobs);
        self.caches.fill_with(Cache::default);
    }

    /// Median microseconds of the last commit, repeated on one rank.
    pub fn commit_time(&mut self, times: usize) -> f64 {
        let run = &mut self.runs[0];
        let steps = run.plan().commit();
        let mut once = || {
            let start = Instant::now();
            run.submit(steps.clone()).expect("a commit");
            start.elapsed().as_secs_f64() * 1e6
        };
        let mut took: Vec<f64> = (0..times).map(|_| once()).collect();
        took.sort_by(f64::total_cmp);
        took[times / 2]
    }

    /// Stream `slot`'s bytes in every kept buffer.
    pub fn state(&self, slot: u32) -> State {
        self.state_upto(slot, self.context)
    }

    /// Stream `slot`'s state, with its first `rows` keys and values.
    pub fn state_upto(&self, slot: u32, rows: usize) -> State {
        let of = |run: &dyn Run| {
            let places = self.places(run, slot, rows);
            let read = |(s, from, len): (Slot, usize, usize)| {
                let mut bytes = vec![0; len];
                let held = run.held();
                held.download(s, from, &mut bytes).expect("kept bytes");
                bytes
            };
            places.into_iter().map(read).collect()
        };
        self.runs.iter().map(|run| of(&**run)).collect()
    }

    /// Puts `state` back as stream `slot`'s.
    pub fn restore(&mut self, slot: u32, state: &State) {
        for (r, kept) in state.iter().enumerate() {
            let places = self.places(&*self.runs[r], slot, self.context);
            for ((s, from, _), bytes) in places.into_iter().zip(kept) {
                let held = self.runs[r].held_mut();
                held.upload_at(s, from, bytes).expect("kept bytes");
            }
        }
    }

    /// Zeroes the kept bytes of `slots`.
    pub fn clear(&mut self, slots: &[u32]) {
        for &slot in slots {
            let mut state = self.state(slot);
            state.iter_mut().flatten().for_each(|b| b.fill(0));
            self.restore(slot, &state);
        }
    }

    /// Slot, offset and length of stream `slot` per kept buffer.
    fn places(&self, run: &dyn Run, slot: u32, rows: usize) -> Vec<(Slot, usize, usize)> {
        let plan = run.plan();
        let mut out = Vec::new();
        for (&(_, s), info) in plan.kept.iter().zip(&plan.kept_info) {
            let bytes = |rows: usize| match info.context {
                1 => s.form.bytes(info.width as usize),
                _ => s.form.bytes(rows * info.width as usize),
            };
            out.push((s, slot as usize * bytes(self.context), bytes(rows)));
        }
        out
    }

    /// The last rule that writes kept buffer `at`.
    pub fn kept_rule(&self, at: usize) -> String {
        let plan = self.runs[0].plan();
        let (_, kept) = plan.kept[at];
        let holds = |x: &Slot| x.buffer == kept.buffer && x.start() == kept.start();
        let writes = |s: &&Step| s.also.iter().chain([&s.write]).any(holds);
        let steps = plan.steps.iter();
        let step = steps.clone().rev().find(writes);
        let step = step.or_else(|| steps.clone().find(|s| s.reads.iter().any(holds)));
        step.map_or("unknown", |s| s.rule).into()
    }
}

/// A rank's runner and device, and the graphs it launches.
type Opened = (Box<dyn Run>, Device, (Graph, Ranked));

/// Opens one rank in the engine's order.
fn open_rank(spec: &Spec, whole: &Graph, recipe: &Recipe, rank: usize) -> Opened {
    let (settings, [slots, context]) = (spec.settings(), spec.room());
    let guess = Device::guess(&settings).with(recipe);
    let cut = cut(whole, recipe, guess, rank, spec.card);
    let sizes = launch_of(&FIRST, &[0], slots, context, Buckets::PLAIN).0;
    let device = resolve_engine(&cut.device, &cut.base, 0, &sizes).expect("a device");
    let plan = Cache::default().lower(&cut.base, 0, &sizes, &device);
    let mut run = open(plan.expect("a first plan"), &settings).expect("a runner");
    let place = place(rank, spec.card);
    let stored = stored_device(run.as_mut(), recipe, &settings, Some(&place), false);
    let stored = stored.expect("a stored device");
    let device = resolve_engine(&stored, &cut.base, 0, &sizes).expect("a device");
    let graphs = (&cut.base, &cut.source);
    let ranked = stage_ranked(graphs, 0, (slots, context), &device, &mut *run, buckets);
    let ranked = ranked.expect("row variants");
    let staged = ranked.owned_sync.as_ref().and_then(|l| l.pending.as_ref());
    if let Some(plan) = staged {
        run.stage_weights(plan).expect("staged weights");
    }
    (run, device, (cut.base, ranked))
}

/// Gives every sequence its own run of pages.
fn pages(run: &mut dyn Run, plan: &Plan) {
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        let ids: Vec<u8> = (0..slot.len as u32).flat_map(u32::to_le_bytes).collect();
        run.held_mut().upload(slot, &ids).expect("a page table");
    }
}

/// Rules of a plan's forward steps, with their counts.
pub fn rules(plan: &Plan) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for step in &plan.steps[plan.forward()] {
        *counts.entry(step.rule).or_default() += 1;
    }
    let all = counts.iter().map(|(rule, n)| format!("{rule} {n}"));
    all.collect::<Vec<_>>().join(", ")
}

/// Forward steps that cross ranks.
fn sums(plan: &Plan) -> Vec<usize> {
    let all = plan.forward();
    all.filter(|&i| plan.steps[i].kernel.crosses()).collect()
}

/// Whether two slots share bytes.
fn meet(a: &Slot, b: &Slot) -> bool {
    let end = |s: &Slot| s.start() + s.bytes();
    a.buffer == b.buffer && a.start() < end(b) && b.start() < end(a)
}

fn is_kept(plan: &Plan, slot: Slot) -> bool {
    plan.kept.iter().any(|(_, k)| meet(k, &slot))
}

/// Whether `step` writes any byte of `slot`.
fn writes(step: &Step, slot: &Slot) -> bool {
    step.also.iter().chain([&step.write]).any(|w| meet(w, slot))
}

/// The next step after `at` that may read `slot`.
pub fn reader(plan: &Plan, at: usize, slot: Slot) -> Option<String> {
    let bytes = |s: &Slot| [s.start(), s.start() + s.bytes()];
    // Parts of the slot still unwritten since.
    let mut left = vec![bytes(&slot)];
    let holds = |left: &[[usize; 2]], s: &Slot| {
        let [from, to] = bytes(s);
        s.buffer == slot.buffer && left.iter().any(|&[a, b]| from < b && a < to)
    };
    for step in &plan.steps[at + 1..] {
        // A launch may also use a buffer it never names.
        let hidden = hidden(step);
        if step.reads.iter().chain(&hidden).any(|s| holds(&left, s)) {
            return Some(entry(step));
        }
        for w in step.also.iter().chain([&step.write]) {
            if w.buffer == slot.buffer {
                let [from, to] = bytes(w);
                let rest = |[a, b]: [usize; 2]| [[a, b.min(from)], [a.max(to), b]];
                left = left.into_iter().flat_map(rest).collect();
                left.retain(|[a, b]| a < b);
            }
        }
        if left.is_empty() {
            return None;
        }
    }
    let mut outputs = plan.outputs.iter();
    let last = outputs.any(|o| holds(&left, &o.slot));
    last.then(|| "the end".into())
}

/// One row of `floats`, or of integers with their bits.
fn tensor(floats: Vec<f32>, integer: bool) -> Tensor {
    let shape = vec![floats.len()];
    match integer {
        true => Tensor::u32(shape, floats.iter().map(|x| x.to_bits()).collect()),
        false => Tensor::f32(shape, floats),
    }
}

/// The graph nodes `step` computes, in order.
fn covers(step: &Step) -> Vec<u32> {
    let mut nodes: Vec<u32> = step.covers.iter().map(|n| n.0).collect();
    nodes.sort_unstable();
    nodes
}

/// The kernel function `step` launches.
pub fn entry(step: &Step) -> String {
    step.kernel.source().entry().to_owned()
}

/// A slot's values, and whether they are integers' bits.
fn values(run: &dyn Run, slot: Slot) -> (Vec<f32>, bool) {
    let read = run.read(slot).expect("a slot's values");
    if let Ok(floats) = read.floats() {
        return (floats.to_vec(), false);
    }
    let words = read.bytes().as_chunks::<4>().0.iter();
    (words.map(|w| f32::from_le_bytes(*w)).collect(), true)
}

/// Whether two vectors hold the same bits.
pub fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
