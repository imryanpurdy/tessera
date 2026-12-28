//! Matmuls of one input or one sum, launched together.

use tessera_device::epilogue::EPI_ADD;
use tessera_device::form_bf16;
use tessera_graph::{Act, Order, Stage};
use tessera_intel_linear::{GemvSite, rows_site, rows_target};
use tessera_linear::io::x_accepts;
use tessera_linear::match_cuda_site;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Step, T, Term, Tree};

use crate::one::{MAX_PARTS, Operands};
use crate::tile::{Entry, GUESS, INTEL_LACKS, Kind, Mat, Tile, strips, tune};

tessera_lower::knob_table! {
    kernel "intel_xjoin" as JoinTune;
    // 1 joins matmuls that share an input.
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    max_parts = 6, knob 2..=6;
    min_n = 2, knob 2..=65_536;
    // 1 lets bf16 matrices join MXFP8 ones.
    bf16 = 1, knob 0..=1;
}

tessera_lower::knob_table! {
    kernel "intel_xsum" as SumTune;
    // 1 joins two matmuls whose outputs are added.
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
}

/// Up to six matmuls, each with an output.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_xjoin",
    sizes = [self.m, self.outputs(), self.mats[0].k],
    work = self.m * self.outputs() * self.mats[0].k,
    guess = GUESS,
    accepts = join_accepts,
    emits = x_accepts(self.tile.y_bf16, form),
    emits_at = output >= self.count || x_accepts(self.tile.y_bf16, form),
    needs = self.tile.needs(),
    order = Order::PerConfig,
    source = self.tile.source(),
    launches = join_launches,
    shape = self.tile.shape(self.parts()),
    load = join_load,
)]
struct IntelXjoin {
    m: usize,
    /// The node itself first, then the earlier ones.
    mats: [Mat; MAX_PARTS],
    count: usize,
    tile: Tile,
}

impl IntelXjoin {
    fn parts(&self) -> &[Mat] {
        &self.mats[..self.count]
    }

    fn outputs(&self) -> usize {
        self.parts().iter().map(|p| p.n).sum()
    }
}

fn join_accepts(k: &IntelXjoin, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.tile.x_bf16, form),
        i => (k.parts().get(i - 1)).is_some_and(|p| p.form.name() == form.name()),
    }
}

fn join_launches(k: &IntelXjoin, step: &Step) -> Vec<Launch> {
    let out = |i| match i {
        0 => step.out(),
        _ => step.out_at(i),
    };
    if k.tile.one {
        let part = |i| [step.read(1 + i), out(i)];
        let with = Operands {
            x: step.read(0),
            more: None,
            parts: (0..k.count).map(part).collect(),
        };
        return k.tile.launch(k.m, k.parts(), None, with);
    }
    let mut args = vec![Arg::count(k.m), Arg::count(k.mats[0].k)];
    let mut first = 0;
    let groups = k.tile.tiles(k.parts());
    for (i, (mat, groups)) in k.parts().iter().zip(groups).enumerate() {
        args.extend([step.read(0), step.read(1 + i), out(i), Arg::count(mat.n)]);
        args.extend((i > 0).then(|| Arg::count(first)));
        first += groups;
    }
    vec![Launch {
        args,
        shape: k.tile.shape(k.parts()),
    }]
}

fn join_load(k: &IntelXjoin, _: usize) -> Option<Load> {
    Some(k.tile.load(k.m, k.parts(), &[k.mats[0].k], Vec::new()))
}

/// Whether the reader's launch can hold the matmul `t`.
fn fuses(tree: &Tree, t: T) -> bool {
    let reader = tree.users(t).first().filter(|_| !tree.root(t));
    reader.is_some_and(|&u| {
        // A clamp is the tanh of a scaled product.
        let tanh = |t: &T| tree.node(*t).term == Term::Stage(Stage::Act(Act::Tanh));
        let scaled = matches!(tree.node(u).term, Term::Stage(Stage::Scale(_)));
        let clamp = scaled && tree.users(u).iter().any(tanh);
        clamp || match_cuda_site(tree, u, rows_site).is_some()
    })
}

/// The joinable matmuls that read `at`'s input, `at` first.
fn siblings(tree: &Tree, at: T, least: usize) -> Option<Vec<(T, GemvSite)>> {
    let joins = |t: T, s: &GemvSite| s.n >= least && !tree.output(t) && !fuses(tree, t);
    let last = rows_site(tree, at).filter(|s| joins(at, s))?;
    let (x, k, forms) = (last.x, last.k, [last.x_bf16, last.y_bf16]);
    let mut found = vec![(at, last)];
    for &t in tree.users(x).iter().rev() {
        if t.0 >= found[found.len() - 1].0.0 {
            continue;
        }
        let Some(site) = rows_site(tree, t).filter(|s| joins(t, s)) else {
            continue;
        };
        let alike = site.x == x && site.k == k && [site.x_bf16, site.y_bf16] == forms;
        // An output read before `at` runs would come too late.
        let early = tree.users(t).iter().any(|u| u.0 < at.0);
        if alike && !early {
            found.push((t, site));
        }
    }
    (found.len() > 1).then_some(found)
}

fn mat_of(site: &GemvSite) -> Mat {
    Mat {
        n: site.n,
        k: site.k,
        form: site.form,
    }
}

fn propose_intel_xjoin(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let knobs = JoinTune::at(&tree.knobs, rows_target(tree));
    if knobs.on() == 0 {
        return None;
    }
    let mut found = siblings(tree, at, knobs.min_n())?;
    let kind = |s: &GemvSite| Kind::of(s.form.name(), s.k);
    let kinds: Vec<Kind> = found.iter().map(|f| kind(&f.1)).collect::<Option<_>>()?;
    // Two storages at most, and only when one is bf16.
    let main = kinds.iter().copied().find(|k| *k != Kind::Bf16);
    let main = main.unwrap_or(Kind::Bf16);
    let mixed = knobs.bf16() != 0;
    let mut kinds = kinds.iter();
    found.retain(|_| {
        let kind = kinds.next();
        kind == Some(&main) || (kind == Some(&Kind::Bf16) && mixed)
    });
    found.truncate(knobs.max_parts().min(MAX_PARTS));
    if found.len() < 2 || found[0].0 != at {
        return None;
    }
    let (count, first) = (found.len(), &found[0].1);
    let second = (found.iter().enumerate())
        .filter(|(_, f)| kind(&f.1) != Some(main))
        .map(|(i, _)| 1 << i)
        .sum();
    let shapes: Vec<[usize; 2]> = found.iter().map(|f| [f.1.n, f.1.k]).collect();
    let mut mats = [mat_of(first); MAX_PARTS];
    for (mat, f) in mats.iter_mut().zip(&found) {
        *mat = mat_of(&f.1);
    }
    let kernel = IntelXjoin {
        m: first.m,
        mats,
        count,
        tile: Tile::new(
            &tune(tree),
            Entry::Parts { count, second },
            [main, if second == 0 { main } else { Kind::Bf16 }],
            &shapes,
            [first.x_bf16, first.y_bf16],
            first.m,
        ),
    };
    let mut reads = vec![Read::Node(first.x)];
    reads.extend(found.iter().map(|f| Read::Node(f.1.w)));
    let mut draft = Draft::new(kernel, reads, first.m * first.n).owning();
    for (t, site) in &found[1..] {
        draft = draft.also(*t, site.m * site.n);
    }
    Some(vec![draft])
}

/// Two matmuls whose outputs are added.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_xsum",
    sizes = [self.m, self.mats[0].n, self.mats[0].k + self.mats[1].k],
    work = self.m * self.mats[0].n * (self.mats[0].k + self.mats[1].k),
    guess = GUESS,
    accepts = sum_accepts,
    emits = x_accepts(self.tile.y_bf16, form),
    needs = self.tile.needs(),
    order = Order::PerConfig,
    source = self.tile.source(),
    launches = sum_launches,
    shape = self.tile.shape(&self.mats),
    load = sum_load,
)]
struct IntelXsum {
    m: usize,
    /// The second is rounded before the first is added.
    mats: [Mat; 2],
    tile: Tile,
}

fn sum_accepts(k: &IntelXsum, input: usize, form: &dyn Stored) -> bool {
    match input % 2 {
        0 => x_accepts(k.tile.x_bf16, form),
        _ => (k.mats.get(input / 2)).is_some_and(|w| w.form.name() == form.name()),
    }
}

fn sum_launches(k: &IntelXsum, step: &Step) -> Vec<Launch> {
    if k.tile.one {
        let with = Operands {
            x: step.read(0),
            more: Some([step.read(2), step.read(3)]),
            parts: vec![[step.read(1), step.out()]],
        };
        return k.tile.launch(k.m, &k.mats, None, with);
    }
    let mut args = Vec::with_capacity(9);
    for (i, mat) in k.mats.iter().enumerate() {
        args.extend([step.read(2 * i), step.read(2 * i + 1), Arg::count(mat.k)]);
    }
    args.extend([step.out(), Arg::count(k.m), Arg::count(k.mats[0].n)]);
    vec![Launch {
        args,
        shape: k.tile.shape(&k.mats),
    }]
}

fn sum_load(k: &IntelXsum, _: usize) -> Option<Load> {
    let inputs = k.mats.map(|w| w.k);
    Some(k.tile.load(k.m, &k.mats, &inputs, Vec::new()))
}

fn propose_intel_xsum(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if SumTune::at(&tree.knobs, rows_target(tree)).on() == 0 {
        return None;
    }
    let (a, epi) = match_cuda_site(tree, at, rows_site)?;
    let other = epi
        .other
        .filter(|o| epi.mode == EPI_ADD && !tree.root(*o))?;
    let b = rows_site(tree, other)?;
    if [a.m, a.n] != [b.m, b.n] || a.x_bf16 != b.x_bf16 {
        return None;
    }
    let tune = tune(tree);
    let entry = Entry::Sum {
        strips: strips(&tune, b.k),
        round: form_bf16(tree.node(other).form)?,
    };
    let kinds = [Kind::of(a.form.name(), a.k)?, Kind::of(b.form.name(), b.k)?];
    let shapes = [[a.n, a.k], [b.n, b.k]];
    let kernel = IntelXsum {
        m: a.m,
        mats: [mat_of(&a), mat_of(&b)],
        tile: Tile::new(&tune, entry, kinds, &shapes, [a.x_bf16, epi.y_bf16], a.m),
    };
    let reads = [a.x, a.w, b.x, b.w].map(Read::Node);
    Some(vec![Draft::new(kernel, reads, a.m * a.n).owning()])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_xjoin", propose_intel_xjoin);
tessera_device::device_rule!(INTEL_LACKS, "intel_xsum", propose_intel_xsum);
