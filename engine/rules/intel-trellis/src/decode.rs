//! Dense EXLR8 trellis decode.

use tessera_graph::Order;
use tessera_linear::Dense;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree, load_key,
};

use crate::{BLOCK, INTEL_LACKS, MAX_ROWS, THREADS, dense_meta, parse_book, rows_for};

tessera_lower::knob_table! {
    kernel "intel_trellis_mma" as DenseTune;
    max_rows = 8, knob 1..=8;
}

/// Flags read by the dense kernel.
pub(crate) fn dense_flags(x_bf16: bool, y_bf16: bool, turned: bool) -> u32 {
    u32::from(x_bf16) | (u32::from(y_bf16) << 1) | (u32::from(turned) << 2)
}

/// Dense trellis matmul for few rows, one column per work-item.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = 1.0e-12,
    // One column per work-item.
    name = dense_entry(self),
    order = Order::PerConfig,
    needs = dense_needs(self),
    accepts = dense_accepts,
    emits = dense_emits,
    source = dense_source(self),
    launches = dense_launches,
    shape = dense_shape(self),
    load = dense_load,
    load_key = load_key((self.m, self.n, self.k, self.k2, self.book, self.rows, self.turned, self.x_bf16, self.y_bf16)),
)]
struct IntelDense {
    x: T,
    w: T,
    turn: Option<[T; 2]>,
    m: usize,
    n: usize,
    k: usize,
    k2: u32,
    book: u32,
    rows: usize,
    turned: bool,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
}

fn dense_entry(k: &IntelDense) -> &'static str {
    dense_meta(k.k2, k.book, k.rows).1
}

fn dense_source(k: &IntelDense) -> Source {
    let (text, entry) = dense_meta(k.k2, k.book, k.rows);
    Source::only(Backend::Intel, text, entry)
}

fn dense_needs(k: &IntelDense) -> Needs {
    Needs {
        group_bytes: (k.rows + 1) * BLOCK * 4,
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn dense_shape(k: &IntelDense) -> Shape {
    Shape::grid((k.n / BLOCK, 1), THREADS)
}

fn dense_accepts(k: &IntelDense, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 | 3 => form.name() == "f32",
        _ => false,
    }
}

fn dense_emits(k: &IntelDense, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

fn dense_launches(k: &IntelDense, step: &Step) -> Vec<Launch> {
    let turn = |i: usize| if k.turned { step.read(i) } else { step.read(0) };
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            turn(2),
            turn(3),
            step.out(),
            Arg::count(k.m),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::value(&dense_flags(k.x_bf16, k.y_bf16, k.turned)),
        ],
        shape: dense_shape(k),
    }]
}

fn dense_load(k: &IntelDense, _: usize) -> Option<Load> {
    let mut reads = vec![
        k.form.bytes(k.m * k.n * k.k) as f64,
        ((if k.x_bf16 { 2 } else { 4 }) * k.m * k.k) as f64,
    ];
    if k.turned {
        reads.push((4 * k.k) as f64);
        reads.push((4 * k.n) as f64);
    }
    Some(Load {
        threads: (k.n / BLOCK) * THREADS,
        group: THREADS,
        trips: (k.k / BLOCK) as f64,
        reads,
        written: ((if k.y_bf16 { 2 } else { 4 }) * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: ((k.rows + 1) * BLOCK * 4) as f64,
        ..Load::default()
    })
}

fn check_dense(tree: &Tree, at: T) -> Option<Result<IntelDense, String>> {
    let site = match Dense::find_half(tree, at, BLOCK, true)? {
        Ok(site) => site,
        Err(e) => return Some(Err(e)),
    };
    let Some((k2, book)) = parse_book(site.form.name()) else {
        return Some(Err(format!(
            "form {} is not an EXLR8 trellis form",
            site.form.name()
        )));
    };
    let cap = DenseTune::of(&tree.knobs).max_rows().min(MAX_ROWS);
    if site.m > cap {
        return Some(Err(format!("m={} is above max_rows={cap}", site.m)));
    }
    if !site.n.is_multiple_of(BLOCK) || !site.k.is_multiple_of(BLOCK) {
        return Some(Err(format!(
            "n={} k={} must be multiples of {BLOCK}",
            site.n, site.k
        )));
    }
    Some(Ok(IntelDense {
        x: site.x,
        w: site.w,
        turn: site.turn,
        m: site.m,
        n: site.n,
        k: site.k,
        k2,
        book,
        rows: rows_for(site.m),
        turned: site.turn.is_some(),
        x_bf16: site.x_bf16,
        y_bf16: site.y_bf16,
        form: site.form,
    }))
}

fn why_dense(tree: &Tree, at: T) -> Option<String> {
    check_dense(tree, at)?.err()
}

fn propose_intel_trellis(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = check_dense(tree, at)?.ok()?;
    let mut reads = vec![Read::Node(site.x), Read::Node(site.w)];
    if let Some([suh, svh]) = site.turn {
        reads.push(Read::Node(suh));
        reads.push(Read::Node(svh));
    }
    let len = site.m * site.n;
    Some(vec![Draft::new(site, reads, len)])
}

tessera_device::device_rule!(
    INTEL_LACKS,
    "intel_trellis_mma",
    propose_intel_trellis,
    why = why_dense
);
