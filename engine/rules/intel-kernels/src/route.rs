//! Intel Xe2 SIMD16 MoE router rule.

use std::fmt::Write;

use tessera_graph::{Act, Order, Stage};
use tessera_kernels::route::{RouteTake, match_bias_shared, route_head, route_take, whole_rows};
use tessera_lower::form::{Load as Stored, bf16_flag, f32_or_bf16};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree, load_key,
    plan_target,
};

use crate::common::{COMMON_KERNEL, kernels_allowed};
use crate::route_row::{self, ENTRY_ROW, ROW_LANES};
use crate::{INTEL_LACKS, Leaked, group_needs, intel, leak_cached};

/// OpenCL kernel body for Intel Xe2 routing.
pub(crate) const ROUTE_KERNEL: &str = include_str!("route.kernel");

/// Maximum width of a routed row.
pub(crate) const ROUTE_MAX_WIDTH: usize = 512;

/// Maximum picks of a row.
pub(crate) const ROUTE_MAX_K: usize = 32;

/// Threads that share a row.
const THREADS: usize = 64;

/// Entry name of the router that shares a row.
pub(crate) const ENTRY_512: &str = "intel_route_512";

/// Static SLM bytes for `intel_route_512` (4 SGs + 32 picks).
pub(crate) const SLM_512: usize = 320;

tessera_lower::knob_table! {
    kernel "intel_route" as RouteTune;
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    // 1 gives each row one thread, where that fits.
    one_thread = 0, knob 0..=1;
    one_thread = 1, chip "0xe223";
}

/// True when `intel_route` is enabled on this target.
fn route_on(tree: &Tree, rows: usize) -> bool {
    RouteTune::at(&tree.knobs, plan_target(tree, rows)).on() == 1 && kernels_allowed()
}

/// Builds and caches OpenCL source for one set of forms.
pub(crate) fn route_text(in_bf16: bool, bias_bf16: bool, out_bf16: bool) -> &'static str {
    static CACHE: Leaked<[bool; 3], str> = Leaked::new();
    let forms = [in_bf16, bias_bf16, out_bf16];
    leak_cached(&CACHE, forms, || {
        let mut defs = String::new();
        for (name, on) in ["IN", "BIAS", "OUT"].iter().zip(forms) {
            if on {
                let _ = writeln!(defs, "#define IK_{name}_BF16 1");
            }
        }
        format!("{defs}{COMMON_KERNEL}{ROUTE_KERNEL}")
    })
}

/// Packs runtime router flags into the kernel bitfield.
pub(crate) fn pack_flags(spec: &RouteSpec) -> u32 {
    u32::from(spec.mid_bf16) | (u32::from(spec.unit_bf16) << 1)
}

/// Configuration for one router launch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RouteSpec {
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) k: usize,
    pub(crate) first: usize,
    pub(crate) in_bf16: bool,
    pub(crate) bias_bf16: bool,
    pub(crate) out_bf16: bool,
    pub(crate) mid_bf16: bool,
    pub(crate) unit_bf16: bool,
    pub(crate) route_scale: f32,
    /// One thread routes a row, from `route_row.kernel`.
    pub(crate) one_thread: bool,
}

impl RouteSpec {
    fn threads(&self) -> usize {
        if self.one_thread { ROW_LANES } else { THREADS }
    }

    fn smem(&self) -> usize {
        if self.one_thread { 0 } else { SLM_512 }
    }
}

/// Intel Xe2 SIMD16 fused MoE router.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_route",
    sizes = [self.0.rows, self.0.width, self.0.k],
    work = self.0.rows * self.0.width * self.0.k,
    guess = GUESS * 0.25,
    accepts = route_accepts,
    emits = route_emits,
    needs = group_needs(self.0.smem(), self.0.threads()),
    order = Order::PerConfig,
    source = route_source(self),
    launches = route_launches,
    shape = Shape::grid((self.0.rows, 1), self.0.threads()),
    load = route_load,
    load_key = load_key((
        (self.0.rows, self.0.width, self.0.k, self.0.first),
        (self.0.in_bf16, self.0.bias_bf16, self.0.out_bf16),
        (pack_flags(&self.0), self.0.route_scale.to_bits(), self.0.one_thread),
    )),
    side_route = true,
)]
struct IntelRoute(RouteSpec);

fn route_accepts(k: &IntelRoute, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == f32_or_bf16(k.0.in_bf16).name(),
        1 => form.name() == f32_or_bf16(k.0.bias_bf16).name(),
        _ => false,
    }
}

fn route_emits(k: &IntelRoute, form: &dyn Stored) -> bool {
    form.name() == f32_or_bf16(k.0.out_bf16).name()
}

fn route_source(k: &IntelRoute) -> Source {
    let s = &k.0;
    if s.one_thread {
        return intel((route_row::row_text(s), ENTRY_ROW));
    }
    intel((route_text(s.in_bf16, s.bias_bf16, s.out_bf16), ENTRY_512))
}

fn route_launches(k: &IntelRoute, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let mut args = vec![step.read(0), step.read(1), step.out(), step.out_at(1)];
    // One thread's text holds every number.
    if !s.one_thread {
        args.extend([
            Arg::value(&s.route_scale),
            Arg::count(s.rows),
            Arg::count(s.width),
            Arg::count(s.k),
            Arg::count(s.first),
            Arg::value(&pack_flags(s)),
        ]);
    }
    vec![Launch {
        args,
        shape: Shape::grid((s.rows, 1), s.threads()),
    }]
}

fn route_load(k: &IntelRoute, _: usize) -> Option<Load> {
    let s = &k.0;
    let th = s.threads();
    let bytes = |bf16: bool| if bf16 { 2 } else { 4 };
    let reads = vec![
        (bytes(s.in_bf16) * s.rows * s.width) as f64,
        (bytes(s.bias_bf16) * s.width) as f64,
    ];
    let written = ((bytes(s.out_bf16) + 4) * s.rows * s.k) as f64;
    let trip = Ops {
        float: 4.0,
        int: 4.0,
        loads: 1.0,
        width: 4.0,
        fresh: 1.0,
        ..Ops::default()
    };
    Some(Load {
        threads: s.rows * th,
        group: th,
        trips: (s.width.div_ceil(th) + s.k) as f64,
        trip,
        reads,
        written,
        flight: 256.0,
        group_bytes: s.smem() as f64,
    })
}

/// Peels an optional `Stage::Act(Act::Sigmoid)` feeding `scores`.
fn peel_sigmoid(tree: &Tree, scores: T, rows: usize, width: usize) -> Option<(T, bool)> {
    let node = tree.node(scores);
    if node.term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let &[logits] = node.args.as_slice() else {
        return None;
    };
    if tree.elements(logits) != rows * width || tree.node(logits).shape.last() != Some(&width) {
        return None;
    }
    Some((logits, bf16_flag(tree.node(logits).form)?))
}

fn propose_route(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let head = route_head(tree, at)?;
    if head.post_softmax || !head.scale.is_finite() {
        return None;
    }
    let RouteTake {
        scores,
        ids,
        top,
        take_bf16,
        scores_bf16,
    } = route_take(tree, head.take)?;
    let (rows, width, k) = (top.rows, top.width, top.k);
    if width > ROUTE_MAX_WIDTH
        || k > ROUTE_MAX_K
        || !route_on(tree, rows)
        || (take_bf16 && !scores_bf16)
        || !whole_rows(tree, &top, scores)
        || !tree.root(ids)
    {
        return None;
    }
    for v in [rows, width, k, top.first] {
        u32::try_from(v).ok()?;
    }
    let (logits, in_bf16) = peel_sigmoid(tree, scores, rows, width)?;
    let (bias, bias_bf16, add_bf16) = match_bias_shared(tree, top.x, scores, width, false)??;
    if add_bf16 {
        return None;
    }
    let mut spec = RouteSpec {
        rows,
        width,
        k,
        first: top.first,
        in_bf16,
        bias_bf16,
        out_bf16: head.out_bf16,
        mid_bf16: scores_bf16,
        unit_bf16: head.unit_bf16,
        route_scale: head.scale,
        one_thread: false,
    };
    let tune = RouteTune::at(&tree.knobs, plan_target(tree, rows));
    spec.one_thread = tune.one_thread() == 1 && route_row::fits(&spec);
    let picks = rows * k;
    let draft = Draft::new(IntelRoute(spec), [logits, bias], picks);
    Some(vec![draft.also(ids, picks)])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_route", propose_route);
