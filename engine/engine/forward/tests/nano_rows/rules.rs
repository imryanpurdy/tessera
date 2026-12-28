//! Places where the launch size changes the kernel.

use super::blame::plain;
use super::model::{SLOTS, Spec};
use super::ranks::{Cut, Launch, RANKS, cut, entry, planned, reader, rules};
use std::array::from_fn;
use std::collections::{BTreeMap, BTreeSet};
use tessera_engine_hooks::Row;
use tessera_lower::{Arg, Device, Plan, Platform, Slot, Step};
use tessera_steps::hazard::{Waves, overlaps};

/// A place and all of its kernels.
type Places = BTreeMap<String, BTreeSet<String>>;

/// `n` rows spread over `users` streams at position `from`.
fn spread(n: u32, users: u32, from: u32) -> Vec<Row> {
    let each = n / users;
    let row = |i: u32| Row {
        slot: i / each,
        token: 1,
        position: from + i % each,
    };
    (0..n).map(row).collect()
}

/// Named launches a server makes. The first has one row.
fn launches(tapped: bool) -> Vec<(String, Launch)> {
    let users = SLOTS as u32;
    let at = |n, users| spread(n, users, 1100);
    let mut out = vec![("1 row".into(), Launch::all(at(1, 1), false))];
    for n in [4, users] {
        let name = format!("{n} users");
        out.push((name, Launch::all(at(n, n), false)));
    }
    if tapped {
        for (n, by) in [
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (8, 1),
            (16, 4),
            (32, 16),
            (64, 16),
        ] {
            let name = format!("verify {n}");
            out.push((name, Launch::all(at(n, by), true)));
        }
    }
    for n in [16, 17, 33, 41, 64] {
        out.push((format!("prompt end {n}"), Launch::piece(at(n, 1))));
    }
    out
}

/// A site in any block, by weight if named.
fn anywhere(site: &str) -> String {
    let site = plain(site);
    let name = site.split_once(':').map_or(site, |(_, weight)| weight);
    let part = |p: &str| match p.parse::<u32>() {
        Ok(_) => "*".to_owned(),
        Err(_) => p.to_owned(),
    };
    name.split('.').map(part).collect::<Vec<_>>().join(".")
}

/// The kernel's name without its row count.
fn kernel(step: &Step) -> String {
    let name = entry(step);
    // Generated names hash their text.
    match name.starts_with("map_") {
        true => format!("generated ({})", step.rule),
        false => name.replace("_x4", ""),
    }
}

/// Kernels by the graph nodes they compute.
fn by_node(plan: &Plan) -> Places {
    let mut out = Places::new();
    for step in &plan.steps[plan.forward()] {
        for node in &step.covers {
            let node = format!("{:06}", node.0);
            out.entry(node).or_default().insert(kernel(step));
        }
    }
    out
}

/// Kernels by site text, for graphs that number nodes differently.
fn by_site(plan: &Plan) -> Places {
    let mut out = Places::new();
    for step in &plan.steps[plan.forward()] {
        let site = anywhere(step.site.as_deref().unwrap_or(""));
        out.entry(site).or_default().insert(kernel(step));
    }
    out
}

/// Each node's site text.
fn names(plan: &Plan) -> BTreeMap<String, String> {
    let nodes = |s: &Step| {
        let site = anywhere(s.site.as_deref().unwrap_or(""));
        let name = |n: &tessera_graph::NodeId| (format!("{:06}", n.0), site.clone());
        s.covers.iter().map(name).collect::<Vec<_>>()
    };
    plan.steps[plan.forward()].iter().flat_map(nodes).collect()
}

fn join(names: Option<&BTreeSet<String>>) -> String {
    let names = names.into_iter().flatten().cloned();
    let all = names.collect::<Vec<_>>().join(" + ");
    if all.is_empty() {
        "nothing".into()
    } else {
        all
    }
}

/// Device bytes of one rank, weights in every plan's form.
fn held(plans: &[Plan]) -> usize {
    let (mut most, mut forms) = (0, BTreeSet::new());
    for plan in plans {
        let weights = plan.weights.iter();
        let weights: Vec<_> = weights.map(|w| (w.weight, w.part, w.bytes())).collect();
        let own: usize = weights.iter().map(|w| w.2).sum();
        most = most.max(plan.buffers.iter().sum::<usize>() - own);
        forms.extend(weights);
    }
    most + forms.iter().map(|f| f.2).sum::<usize>()
}

/// Host bytes to read back every step of `plan`.
fn traced(plan: &Plan) -> usize {
    let steps = plan.steps[plan.forward()].iter();
    let slots = steps.flat_map(|s| s.also.iter().chain([&s.write]));
    slots.map(|slot| slot.len * 4).sum()
}

/// Lines of one graph, equal changes joined.
fn compare(cut: &Cut, parts: &Cut, (spec, tapped): (&Spec, bool), most: usize) -> Vec<String> {
    let lower = |launch: &Launch| {
        let apart = tapped && launch.apart();
        let cut = if apart { parts } else { cut };
        let (plan, base) = planned(cut, launch, spec.room(), tapped);
        (plan, base && !apart)
    };
    let mut launches = launches(tapped).into_iter();
    let (_, first) = launches.next().expect("a one-row launch");
    let one = lower(&first).0;
    let mut plans = vec![one.clone()];
    let mut found: BTreeMap<[String; 3], BTreeSet<String>> = BTreeMap::new();
    for (name, launch) in launches.filter(|(_, l)| l.rows.len() <= most) {
        let (many, base) = lower(&launch);
        plans.push(many.clone());
        let of = if base { by_node } else { by_site };
        let (was, now) = (of(&one), of(&many));
        let sites = names(&one);
        let places: BTreeSet<_> = was.keys().chain(now.keys()).collect();
        for place in places.into_iter().filter(|p| was.get(*p) != now.get(*p)) {
            let site = sites.get(place).unwrap_or(place).clone();
            let key = [site, join(was.get(place)), join(now.get(place))];
            found.entry(key).or_default().insert(name.clone());
        }
    }
    let graph = if tapped { "drafting" } else { "plain" };
    for (rows, plan) in [("one", plans.first()), ("most", plans.last())] {
        let rules = plan.map(rules).unwrap_or_default();
        println!("{graph} | {rows} rows run {rules}");
    }
    let gib = |bytes: usize| (RANKS * bytes) as f64 / f64::from(1 << 30);
    println!(
        "{graph} | {RANKS} ranks hold {:.2} GiB | a read back takes up to {:.2} GiB",
        gib(held(&plans)),
        gib(plans.iter().map(traced).max().unwrap_or(0))
    );
    let line = |([site, was, now], names): ([String; 3], BTreeSet<String>)| {
        let names = names.into_iter().collect::<Vec<_>>().join(", ");
        format!("{graph} | {site} | {names} | 1 row: {was} | here: {now}")
    };
    found.into_iter().map(line).collect()
}

/// Pairs of commit steps that must keep their order.
fn ordered(plan: &Plan) -> usize {
    let waves = &Waves::new(plan, true);
    let steps = &plan.steps[plan.commit()];
    let after = |i: usize| steps[..i].iter().filter(move |s| waves.clash(s, &steps[i]));
    (0..steps.len()).map(|i| after(i).count()).sum()
}

/// Buffers that `step` launches with and never names.
pub fn hidden(step: &Step) -> Vec<Slot> {
    let named = || step.reads.iter().chain([&step.write]).chain(&step.also);
    let slot = |arg: &Arg| match arg {
        Arg::Buffer(slot, _) if !named().any(|&k| overlaps(k, *slot)) => Some(*slot),
        _ => None,
    };
    let launches = step.launches();
    let args = launches.iter().flat_map(|l| &l.args);
    args.filter_map(slot).collect()
}

fn hides(step: &Step) -> bool {
    !hidden(step).is_empty()
}

/// Kernels of a long step with writes that nobody reads.
pub fn unread(spec: &Spec, knobs: &str, rows: u32) -> BTreeSet<String> {
    let whole = spec.graph(false);
    let recipe = spec.recipe(&whole, knobs);
    let chip = Platform::preset("intel", "0xe223").expect("a chip preset");
    let device = Device::default().on(chip).with(&recipe);
    let cut = cut(&whole, &recipe, device, 0, true);
    let launch = Launch::all(spread(rows, rows, spec.context as u32 / 2 + 40), false);
    let plan = planned(&cut, &launch, spec.room(), false).0;
    println!("{rows} rows run {}", rules(&plan));
    let mut out = BTreeSet::new();
    for at in plan.forward() {
        let step = &plan.steps[at];
        for (i, &slot) in [&step.write].into_iter().chain(&step.also).enumerate() {
            let kept = plan.kept.iter().any(|(_, k)| overlaps(*k, slot));
            if slot.len == 0 || kept {
                continue;
            }
            match reader(&plan, at, slot) {
                None => _ = out.insert(format!("{} output {i}", entry(step))),
                Some(by) if i > 0 => println!("{} output {i} is read by {by}", entry(step)),
                Some(_) => {}
            }
        }
    }
    out
}

/// Lines of checks whose commit steps have an order.
pub fn commits(spec: &Spec, knobs: &str) -> Vec<String> {
    let whole = spec.graph(true);
    let recipe = spec.recipe(&whole, knobs);
    let chip = Platform::preset("intel", "0xe223").expect("a chip preset");
    let device = Device::default().on(chip).with(&recipe);
    let cut = cut(&whole, &recipe, device, 0, true);
    let mut lines = Vec::new();
    for (name, launch) in launches(true).into_iter().filter(|(_, l)| l.verify) {
        let plan = planned(&cut, &launch, spec.room(), true).0;
        let steps = &plan.steps[plan.commit()];
        let count = |of: fn(&Step) -> bool| steps.iter().filter(|s| of(s)).count();
        let (laned, hidden) = (count(|s| s.lane != 0), count(hides));
        let waits = ordered(&plan) + hidden;
        let line = format!(
            "{name} | {} forward steps, commit of {}, {laned} on side lanes, {} copies, {waits} \
             in order",
            plan.forward().len(),
            steps.len(),
            plan.promote().len()
        );
        println!("{line}");
        if steps.is_empty() || waits > 0 {
            lines.push(line);
        }
    }
    lines
}

/// The basis of early reads: launches, slots and weights.
fn seen(plan: &Plan) -> Vec<String> {
    let step = |s: &Step| {
        let shapes: Vec<_> = s.launches().iter().map(|l| l.shape).collect();
        let slots = (&s.reads, s.write, &s.also);
        format!("{} {} {slots:?} {shapes:?}", entry(s), s.lane)
    };
    let weight = |w: &tessera_lower::Loaded| format!("{:?} {}", w.slot, w.bytes());
    let steps = plan.steps.iter().map(step);
    steps.chain(plan.weights.iter().map(weight)).collect()
}

/// Small launches that some rank plans another way.
pub fn uneven(spec: &Spec, knobs: &str) -> Vec<String> {
    let whole = spec.graph(true);
    let recipe = spec.recipe(&whole, knobs);
    let chip = Platform::preset("intel", "0xe223").expect("a chip preset");
    let device = Device::default().on(chip).with(&recipe);
    let cuts: [Cut; RANKS] = from_fn(|rank| cut(&whole, &recipe, device.clone(), rank, true));
    let mut lines = Vec::new();
    for (name, launch) in launches(true) {
        if launch.rows.len() > 16 {
            continue;
        }
        let plans = cuts.each_ref();
        let [first, rest @ ..] = plans.map(|c| seen(&planned(c, &launch, spec.room(), true).0));
        for (rank, other) in rest.iter().enumerate() {
            let at = first.iter().zip(other).position(|(a, b)| a != b);
            let at = at.or((first.len() != other.len()).then_some(first.len().min(other.len())));
            lines.extend(at.map(|at| format!("{name}, rank {}: line {at}", rank + 1)));
        }
        println!("{name}: {} steps and weights a rank", first.len());
    }
    lines
}

/// A line per place whose kernels change by `most` rows.
pub fn changes(spec: &Spec, knobs: &str, most: usize) -> Vec<String> {
    let mut lines = Vec::new();
    for tapped in [false, true] {
        let whole = spec.graph(tapped);
        let recipe = spec.recipe(&whole, knobs);
        let chip = Platform::preset("intel", "0xe223").expect("a chip preset");
        let device = Device::default().on(chip).with(&recipe);
        let parts = cut(&spec.apart(), &recipe, device.clone(), 0, true);
        let cut = cut(&whole, &recipe, device, 0, true);
        lines.extend(compare(&cut, &parts, (spec, tapped), most));
    }
    lines
}
