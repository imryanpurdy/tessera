//! Fused residual add and RMS norm, per warp or block.

use crate::WIDE;
use crate::norm::lane_norm::{
    HcSpec, RowCfg, RowSpec, rms_plus_one, row_body, row_launches, row_load, row_needs, row_shape,
    row_tag,
};
use tessera_codegen::prelude::kernel;
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, plan_entry, writable};
use tessera_lower::{Draft, Kernel, Launch, Load, Source, Step, T, Term, Tree, sites};

/// Fused add + RMS norm over `rows` of `width`, one launch.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = add_norm_name(self),
    launches = add_norm_launches,
    shape = row_shape(self.rows, self.block, self.warps, self.lanes),
    work = self.rows * self.width,
    needs = row_needs(self.block, self.warps, self.lanes),
    // Rows sum alike at any count. Other kernels differ.
    order = Order::PerConfig,
    accepts = add_norm_accepts,
    emits = form.name() == self.out_form.name(),
    emits_at = add_norm_emits_at,
    source = add_norm_source,
    source_key = add_norm_spec(self).source_key(add_norm_name(self)),
    load = add_norm_load,
    load_key = add_norm_spec(self).load_key(add_norm_name(self), self.rows, self.eps),
    unproven,
)]
pub(crate) struct AddLaneNorm {
    pub lanes: usize,
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
    pub add3: bool,
    pub weighted: bool,
    pub plus_one: bool,
    pub w_groups: u32,
    pub save_sum: bool,
    pub block: bool,
    pub warps: u32,
    pub cache_trips: u32,
    pub ahead: u32,
    pub a_form: &'static dyn Stored,
    pub b_form: &'static dyn Stored,
    pub c_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
    pub sum_form: &'static dyn Stored,
    pub hc: HcSpec,
}

fn add_norm_name(k: &AddLaneNorm) -> &'static str {
    const HC: [&str; 8] = [
        "lane_add_rms_hc",
        "lane_add_norm_hc",
        "lane_add3_rms_hc",
        "lane_add3_norm_hc",
        "block_add_rms_hc",
        "block_add_norm_hc",
        "block_add3_rms_hc",
        "block_add3_norm_hc",
    ];
    if k.hc.on {
        return HC[usize::from(k.block) * 4 + usize::from(k.add3) * 2 + usize::from(k.weighted)];
    }
    const NAMES: [&str; 24] = [
        "lane_add_rms",
        "lane_add_rms_save",
        "lane_add_norm",
        "lane_add_norm1",
        "lane_add_norm_save",
        "lane_add_norm1_save",
        "lane_add3_rms",
        "lane_add3_rms_save",
        "lane_add3_norm",
        "lane_add3_norm1",
        "lane_add3_norm_save",
        "lane_add3_norm1_save",
        "block_add_rms",
        "block_add_rms_save",
        "block_add_norm",
        "block_add_norm1",
        "block_add_norm_save",
        "block_add_norm1_save",
        "block_add3_rms",
        "block_add3_rms_save",
        "block_add3_norm",
        "block_add3_norm1",
        "block_add3_norm_save",
        "block_add3_norm1_save",
    ];
    let tail = if k.weighted {
        2 + usize::from(k.save_sum) * 2 + usize::from(k.plus_one)
    } else {
        usize::from(k.save_sum)
    };
    NAMES[usize::from(k.block) * 12 + usize::from(k.add3) * 6 + tail]
}

fn add_norm_accepts(k: &AddLaneNorm, input: usize, form: &dyn Stored) -> bool {
    let pro = 2 + usize::from(k.add3) + usize::from(k.weighted);
    let want = match input {
        0 => k.a_form,
        1 => k.b_form,
        2 if k.add3 => k.c_form,
        2 if k.weighted => k.w_form,
        3 if k.add3 && k.weighted => k.w_form,
        n if k.hc.on && n == pro => k.hc.hyper,
        n if k.hc.on && n == pro + 1 => k.hc.inj,
        _ => return !form.narrow(),
    };
    form.name() == want.name()
}

fn add_norm_emits_at(k: &AddLaneNorm, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 => form.name() == k.out_form.name(),
        1 if k.save_sum => form.name() == k.sum_form.name(),
        _ => !form.narrow(),
    }
}

fn add_norm_spec(k: &AddLaneNorm) -> RowSpec {
    RowSpec {
        b_form: k.b_form,
        c_form: k.c_form,
        sum_form: k.sum_form,
        add2: true,
        add3: k.add3,
        plus_one: k.plus_one,
        w_groups: k.w_groups,
        save_sum: k.save_sum,
        reload_sum: k.save_sum && k.sum_form.name() == F32_FORM.name(),
        hc: k.hc,
        ..RowSpec::base(
            k.lanes,
            k.width,
            k.block,
            k.warps,
            k.cache_trips,
            k.ahead,
            k.a_form,
            k.w_form,
            k.out_form,
            k.weighted,
        )
    }
}

fn add_norm_launches(k: &AddLaneNorm, step: &Step) -> Vec<Launch> {
    row_launches(k, add_norm_spec(k), step, k.rows, k.eps, (0, 0))
}

fn add_norm_source(k: &AddLaneNorm) -> Source {
    let body = row_body(add_norm_spec(k));
    let tag = row_tag(k.width, k.block, k.warps, k.cache_trips, k.ahead, k.lanes);
    let grp = if k.w_groups > 1 {
        format!("_g{}", k.w_groups)
    } else {
        String::new()
    };
    let h = k.hc;
    let pro = if h.on && (2..=4).contains(&h.hc) && h.at <= 2 {
        format!(
            "_hc{}a{}{}",
            h.hc,
            h.at,
            if h.round_bf16 { "r" } else { "" }
        )
    } else {
        String::new()
    };
    let stem = format!("{}{tag}{grp}{pro}", k.name());
    let fs = [
        (true, k.a_form),
        (true, k.b_form),
        (k.add3, k.c_form),
        (k.weighted, k.w_form),
        (true, k.out_form),
        (k.save_sum, k.sum_form),
        (h.on, h.hyper),
        (h.on, h.inj),
    ];
    let forms: Vec<_> = fs
        .into_iter()
        .filter(|e| e.0)
        .map(|(_, f)| f.name())
        .collect();
    Source::named(body, plan_entry(&stem, &forms))
}

fn add_norm_load(k: &AddLaneNorm, _: usize) -> Option<Load> {
    row_load(&add_norm_spec(k), k.rows, 1)
}

/// Rounds `x` to bf16 precision with round-to-nearest-even bits.
#[kernel]
pub(crate) fn round_bf16(x: f32) -> f32 {
    let b = x.to_bits();
    if (b & 0x7f80_0000) == 0x7f80_0000 && (b & 0x007f_ffff) != 0 {
        f32::from_bits(b | 0x0040_0000)
    } else {
        f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    }
}

/// Full-length `Stage::Add` operands of `t`, if elementwise add.
pub(crate) fn add_operands(tree: &Tree, t: T, len: usize) -> Option<(T, T)> {
    let n = tree.node(t);
    match (&n.term, n.args.as_slice()) {
        (Term::Stage(Stage::Add), &[a, b])
            if tree.elements(a) == len && tree.elements(b) == len =>
        {
            Some((a, b))
        }
        _ => None,
    }
}

/// Strips views down to the value beneath, optionally keeping expands.
fn strip_views(tree: &Tree, mut t: T, keep_expand: bool) -> T {
    while !tree.root(t) {
        match &tree.node(t).term {
            Term::Op(Op::View(View::Reshape(_))) => t = tree.node(t).args[0],
            Term::Op(Op::View(View::Expand { .. })) if !keep_expand => t = tree.node(t).args[0],
            _ => break,
        }
    }
    t
}

/// Matches `Add(hyper, Mul(Expand y, Expand inj))` under views at `t`.
fn hc_operands(tree: &Tree, t: T) -> Option<(T, T, T)> {
    let n = tree.node(strip_views(tree, t, false));
    let (Term::Stage(Stage::Add), &[l, r]) = (&n.term, n.args.as_slice()) else {
        return None;
    };
    let exp = |x| match &tree.node(x).term {
        Term::Op(Op::View(View::Expand { axis, .. })) => {
            Some((*axis == 1, strip_views(tree, x, false)))
        }
        _ => None,
    };
    for (h, m) in [(l, r), (r, l)] {
        let mn = tree.node(strip_views(tree, m, false));
        let (Term::Stage(Stage::Mul), &[p, q]) = (&mn.term, mn.args.as_slice()) else {
            continue;
        };
        let (y, inj) = match (exp(p), exp(q)) {
            (Some((true, y)), Some((false, i))) | (Some((false, i)), Some((true, y))) => (y, i),
            _ => continue,
        };
        let hyper = strip_views(tree, h, true);
        if !matches!(
            tree.node(hyper).term,
            Term::Op(Op::View(View::Expand { .. }))
        ) {
            return Some((hyper, y, inj));
        }
    }
    None
}

/// Matches hc post `t` and validates shapes, streams, readers.
fn match_hc(
    tree: &Tree,
    t: T,
    at: T,
    len: usize,
    w: usize,
    rows: usize,
) -> Option<(T, T, T, u32, bool)> {
    let round_bf16 = match tree.node(t).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let (hyper, y, inj) = hc_operands(tree, t)?;
    let yc = tree.elements(y);
    let hc = (yc != 0 && len.is_multiple_of(yc)).then(|| (len / yc) as u32)?;
    let sole = !tree.root(t)
        && (0..tree.len())
            .filter(|&i| tree.node(T(i as u32)).args.contains(&t))
            .eq([at.0 as usize]);
    let ok = (2..=4).contains(&hc)
        && rows.is_multiple_of(hc as usize)
        && tree.elements(hyper) == len
        && tree.elements(inj) == rows
        && tree.node(hyper).shape.last() == Some(&w)
        && tree.node(y).shape.last() == Some(&w)
        && sole;
    ok.then_some((hyper, y, inj, hc, round_bf16))
}

/// Finds hc post in sum's addends, keeping interp order.
fn hc_plan(
    tree: &Tree,
    sum: T,
    a: T,
    b: T,
    len: usize,
    w: usize,
    rows: usize,
) -> Option<(T, T, T, T, Option<T>, HcSpec)> {
    let mk = |(hyper, y, inj, hc, round_bf16), mid, tail, at| {
        let (hf, inf) = (plain(tree.node(hyper).form), plain(tree.node(inj).form));
        Some((
            hyper,
            y,
            inj,
            mid,
            tail,
            HcSpec {
                on: true,
                hc,
                at,
                round_bf16,
                hyper: hf,
                inj: inf,
            },
        ))
    };
    for (post, r) in [(a, b), (b, a)] {
        if let Some(h) = match_hc(tree, post, sum, len, w, rows) {
            return match add_operands(tree, r, len) {
                Some((u, v)) => mk(h, u, Some(v), 2),
                None => mk(h, r, None, 0),
            };
        }
    }
    for (r, o) in [(a, b), (b, a)] {
        if let Some((u, v)) = add_operands(tree, r, len) {
            for (p, m) in [(u, v), (v, u)] {
                if let Some(h) = match_hc(tree, p, r, len, w, rows) {
                    return mk(h, m, Some(o), u32::from(p == v));
                }
            }
        }
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (sum, w, eps, weighted, plus_one, w_groups, len, width) =
        if let Some((x, g, eps, len, width, groups)) = rms_plus_one(tree, at) {
            (x, Some(g), eps, true, true, groups, len, width)
        } else {
            let s: sites::Stage = tree.site(at)?;
            let (eps, weighted) = s.rms()?;
            let w = s.operand.map(|(o, _)| o);
            (s.x, w, eps, weighted, false, 1, s.len, s.width)
        };
    if !width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let (a, b) = add_operands(tree, sum, len)?;
    let save_sum = tree.root(sum);
    let form = |t| plain(tree.node(t).form);
    let out_form = writable(tree.node(at).form);
    let sum_form = if save_sum {
        writable(tree.node(sum).form)
    } else {
        F32_FORM
    };
    let w_form = w.map_or(F32_FORM, form);
    let rows = len / width;
    let cfg = RowCfg::at(&tree.knobs, "add_rms_norm", crate::plan_target(tree, rows));
    let (block, warps) = (cfg.use_block(rows, width), cfg.warps(width));
    let make = |reads: Vec<T>, forms: [&'static dyn Stored; 3], add3: bool, choice, hc: HcSpec| {
        let kernel = AddLaneNorm {
            lanes: tree.lanes,
            rows,
            width,
            eps,
            add3,
            weighted,
            plus_one,
            w_groups,
            save_sum,
            block,
            warps,
            cache_trips: if hc.on { 0 } else { cfg.cache_trips },
            ahead: if hc.on { cfg.ahead.min(2) } else { cfg.ahead },
            a_form: forms[0],
            b_form: forms[1],
            c_form: forms[2],
            w_form,
            out_form,
            sum_form,
            hc,
        };
        let d = Draft::new(kernel, reads, len).choice(choice);
        if save_sum { d.also(sum, len) } else { d }
    };
    let r2 = [a, b].into_iter().chain(w).collect();
    let f2 = [form(a), form(b), F32_FORM];
    let mut drafts = vec![make(r2, f2, false, 0, HcSpec::OFF)];
    // Fuse a 3-way add (`x + (a + b)`) keeping order.
    let tb = (!tree.root(b)).then(|| add_operands(tree, b, len).map(|(u, v)| [u, v, a]));
    let ta = (!tree.root(a)).then(|| add_operands(tree, a, len).map(|(u, v)| [u, v, b]));
    if let Some([x0, x1, x2]) = tb.flatten().or_else(|| ta.flatten()) {
        let r3 = [x0, x1, x2].into_iter().chain(w).collect();
        let f3 = [form(x0), form(x1), form(x2)];
        drafts.push(make(r3, f3, true, 1, HcSpec::OFF));
    }
    // Fuse the hyper-connection post into the residuals, never caching.
    if let Some((hyper, y, inj, mid, tail, hc)) = hc_plan(tree, sum, a, b, len, width, rows) {
        let reads = [y, mid]
            .into_iter()
            .chain(tail)
            .chain(w)
            .chain([hyper, inj])
            .collect();
        let forms = [form(y), form(mid), tail.map_or(F32_FORM, form)];
        let add3 = tail.is_some();
        drafts.push(make(reads, forms, add3, 2 + usize::from(add3), hc));
    }
    Some(drafts)
}

tessera_lower::rule!("add_rms_norm", propose);
