//! Intel Xe2 wide-residual steps that end in an RMSNorm.

use tessera_device::form_bf16;
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Step, T, Term, Tree, load_key, plan_target,
};

use crate::common::{kernels_allowed, repeats_axis};
use crate::wide_row::{self, ENTRY_ROW, Forms, ROW_SLM};
use crate::{INTEL_LACKS, group_needs, intel};

const MAX_STREAMS: usize = 8;
const NORM_THREADS: usize = 256;

/// OpenCL source of the readout and its norm.
pub(crate) const WIDE_SOURCE: &str = concat!(
    include_str!("common.kernel"),
    "\n",
    include_str!("wide_residual.kernel")
);

tessera_lower::knob_table! {
    kernel "intel_wide_residual" as WideTune;
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
}

fn wide_enabled(tree: &Tree, rows: usize) -> bool {
    WideTune::at(&tree.knobs, plan_target(tree, rows)).on() == 1 && kernels_allowed()
}

/// Write-path scaling and retention forget hyperparameters.
#[derive(Clone, Copy, Debug)]
struct GateCfg {
    scale: f32,
    forget: f32,
}

/// A readout with its norm, or a write before them.
#[derive(Clone, Copy, Debug)]
enum WideOp {
    ReadNorm(f32),
    WrNorm(GateCfg, f32, bool),
    WrNorm2(GateCfg, f32, f32, bool),
}

/// Intel Xe2 SIMD16 wide-residual kernel that norms a readout.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.spec().0,
    sizes = [self.rows, self.streams, self.dim],
    work = self.work_ops(),
    guess = self.guess_val(),
    order = Order::PerConfig,
    accepts = self.accepts_in(input, form),
    emits = self.emits_out(0, form),
    emits_at = self.emits_out(output, form),
    needs = group_needs(self.slm_bytes(), NORM_THREADS),
    source = intel(self.text()),
    launches = IntelWide::launches,
    load = IntelWide::load_cost,
    load_key = load_key((
        self.spec(),
        self.rows,
        self.streams,
        self.dim,
        self.mask,
        self.emits_streams(),
    )),
)]
struct IntelWide {
    op: WideOp,
    rows: usize,
    streams: usize,
    dim: usize,
    mask: u16,
}

impl IntelWide {
    /// Kernel name and count of inputs.
    fn spec(&self) -> (&'static str, usize) {
        match self.op {
            WideOp::ReadNorm(_) => ("intel_wide_read_norm", 3),
            WideOp::WrNorm(..) => ("intel_wide_write_read_norm", 6),
            WideOp::WrNorm2(..) => ("intel_wide_write_read_norm2", 8),
        }
    }

    fn emits_streams(&self) -> bool {
        matches!(
            self.op,
            WideOp::WrNorm(_, _, true) | WideOp::WrNorm2(_, _, _, true)
        )
    }

    fn slm_bytes(&self) -> usize {
        match self.op {
            WideOp::ReadNorm(_) => 96,
            _ => ROW_SLM,
        }
    }

    /// Program text and entry.
    fn text(&self) -> (&'static str, &'static str) {
        match self.op {
            WideOp::ReadNorm(_) => (WIDE_SOURCE, "iwr_read_norm"),
            _ => (wide_row::row_text(self.streams, self.dim), ENTRY_ROW),
        }
    }

    /// Whether `wide_row.kernel` takes this write and its norms.
    fn fits(&self) -> bool {
        let norms = 1 + usize::from(matches!(self.op, WideOp::WrNorm2(..)));
        let reads = self.spec().1;
        let forms = Forms {
            reads: (0..reads).all(|bit| self.bit_bf16(bit)),
            norms: [reads, reads + norms - 1].map(|bit| self.bit_bf16(bit)),
            stored: self.emits_streams().then(|| self.bit_bf16(reads + norms)),
        };
        wide_row::fits(self.streams, self.dim, &forms)
    }

    fn work_ops(&self) -> usize {
        let s = self.rows * self.streams * self.dim;
        let d = self.rows * self.dim;
        match self.op {
            WideOp::ReadNorm(_) => s * 2 + d * 3,
            WideOp::WrNorm(..) => s * 5 + d * 3,
            WideOp::WrNorm2(..) => s * 7 + d * 6,
        }
    }

    fn guess_val(&self) -> f64 {
        match self.op {
            WideOp::ReadNorm(_) => GUESS * 0.1,
            WideOp::WrNorm(..) => GUESS * 0.04,
            WideOp::WrNorm2(..) => GUESS * 0.05,
        }
    }

    fn bit_bf16(&self, bit: usize) -> bool {
        ((self.mask >> bit) & 1) != 0
    }

    fn accepts_in(&self, idx: usize, form: &dyn Stored) -> bool {
        idx < self.spec().1 && form_bf16(form) == Some(self.bit_bf16(idx))
    }

    fn emits_out(&self, idx: usize, form: &dyn Stored) -> bool {
        let ok = match self.op {
            WideOp::ReadNorm(_) => idx == 0,
            WideOp::WrNorm(_, _, emit) => idx == 0 || (emit && idx == 1),
            WideOp::WrNorm2(_, _, _, emit) => idx <= 1 || (emit && idx == 2),
        };
        ok && form_bf16(form) == Some(self.bit_bf16(self.spec().1 + idx))
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let shape = Shape::grid((self.rows, 1), NORM_THREADS);
        let sizes = [self.rows, self.streams, self.dim].map(Arg::count);
        let (gate, eps, two) = match self.op {
            WideOp::ReadNorm(eps) => {
                let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
                args.extend(sizes);
                args.extend([Arg::value(&eps), Arg::count(usize::from(self.mask))]);
                return vec![Launch { args, shape }];
            }
            WideOp::WrNorm(gate, eps, _) => (gate, [eps; 2], 0),
            WideOp::WrNorm2(gate, a, b, _) => (gate, [a, b], 1),
        };
        // One norm alone names its readout twice.
        let last = 4 + 2 * two;
        let mut args: Vec<Arg> = [2, 3, 4, last, 0, 1, 5, last + 1]
            .map(|i| step.read(i))
            .into();
        let emit = self.emits_streams();
        let streams_out = if emit { two + 1 } else { 0 };
        args.extend([two, 0, streams_out].map(|i| step.out_at(i)));
        args.extend(sizes);
        args.extend([gate.scale, gate.forget, eps[0], eps[1]].map(|v| Arg::value(&v)));
        let form = usize::from(self.bit_bf16(self.spec().1)) | (two << 1);
        args.extend([usize::from(emit), form].map(Arg::count));
        vec![Launch { args, shape }]
    }

    fn load_cost(&self, _: usize) -> Option<Load> {
        let se = self.rows * self.streams * self.dim;
        let de = self.rows * self.dim;
        let width_of = |bit: usize| if self.bit_bf16(bit) { 2.0 } else { 4.0 };
        let rd_s = width_of(0) * (se as f64);
        let rd_u = width_of(1) * (de as f64);
        let s_f = self.streams as f64;
        let (reads, written) = match self.op {
            WideOp::ReadNorm(_) => (
                vec![rd_s, width_of(1) * s_f, width_of(2) * (self.dim as f64)],
                width_of(3) * (de as f64),
            ),
            WideOp::WrNorm(_, _, emit) => (
                vec![
                    rd_s,
                    rd_u,
                    (width_of(2) + width_of(3) + width_of(4)) * s_f,
                    width_of(5) * (self.dim as f64),
                ],
                width_of(6) * (de as f64) + if emit { width_of(7) * (se as f64) } else { 0.0 },
            ),
            WideOp::WrNorm2(_, _, _, emit) => (
                vec![
                    rd_s,
                    rd_u,
                    (width_of(2) + width_of(3) + width_of(4) + width_of(6)) * s_f,
                    (width_of(5) + width_of(7)) * (self.dim as f64),
                ],
                (width_of(8) + width_of(9)) * (de as f64)
                    + if emit {
                        width_of(10) * (se as f64)
                    } else {
                        0.0
                    },
            ),
        };
        Some(Load {
            threads: self.rows * NORM_THREADS,
            group: NORM_THREADS,
            trips: (self.dim / 4).div_ceil(NORM_THREADS) as f64,
            trip: Ops {
                float: s_f * 8.0,
                loads: s_f + 1.0,
                stores: s_f + 1.0,
                fresh: 1.0,
                ..Ops::default()
            },
            reads,
            written,
            flight: s_f * 16.0,
            group_bytes: self.slm_bytes() as f64,
        })
    }
}

#[derive(Clone, Copy)]
struct ReadSite {
    streams_in: T,
    logit: T,
    dims: [usize; 3],
}

struct WriteSite {
    streams_in: T,
    update: T,
    w_logit: T,
    r_logit: T,
    dims: [usize; 3],
    gate: GateCfg,
}

/// Tree scanner matching wide-residual stream ops and fusions.
struct WideScan<'a> {
    tree: &'a Tree<'a>,
}

impl<'a> WideScan<'a> {
    /// The value below views with repeated rows.
    fn peel_views(&self, mut id: T) -> T {
        while !self.tree.leaf(id) && !self.tree.output(id) && !self.tree.appends(id) {
            let node = self.tree.node(id);
            let same = match node.term {
                Term::Op(Op::View(View::Reshape(_) | View::Expand { .. })) => true,
                // Split rows cut a rank's share out of the repeats.
                Term::Op(Op::View(View::Slice { axis, .. })) => {
                    repeats_axis(self.tree, node.args[0], axis)
                }
                _ => false,
            };
            if !same {
                break;
            }
            id = node.args[0];
        }
        id
    }

    fn stream_dims(&self, id: T) -> Option<[usize; 3]> {
        let sh = &self.tree.node(id).shape;
        if sh.len() < 2 {
            return None;
        }
        let dim = *sh.last()?;
        let streams = sh[sh.len() - 2];
        let rows: usize = sh[..sh.len() - 2].iter().product();
        if !(2..=MAX_STREAMS).contains(&streams) || dim == 0 || !dim.is_multiple_of(4) || rows == 0
        {
            return None;
        }
        i32::try_from(rows).ok()?;
        u32::try_from(dim).ok()?;
        Some([rows, streams, dim])
    }

    fn bf16_bits(&self, ins: &[T], outs: &[T]) -> Option<u16> {
        let mut mask = 0u16;
        for (bit, &id) in ins.iter().enumerate() {
            mask |= u16::from(form_bf16(self.tree.node(id).form)?) << bit;
        }
        for (off, &id) in outs.iter().enumerate() {
            mask |= u16::from(form_bf16(writable(self.tree.node(id).form))?) << (ins.len() + off);
        }
        Some(mask)
    }

    fn sigmoid_arg(&self, id: T) -> Option<T> {
        let node = self.tree.node(id);
        (!self.tree.root(id) && node.term == Term::Stage(Stage::Act(Act::Sigmoid)))
            .then(|| node.args[0])
    }

    fn scan_read(&self, at: T) -> Option<ReadSite> {
        let node = self.tree.node(at);
        let Term::Op(Op::Mix(ax)) = node.term else {
            return None;
        };
        let [streams_in, w_node] = node.args.as_slice() else {
            return None;
        };
        let dims = self.stream_dims(*streams_in)?;
        let rank = self.tree.node(*streams_in).shape.len();
        if ax as usize + 2 != rank || self.tree.leaf(*w_node) || self.tree.output(*w_node) {
            return None;
        }
        let sig = self.peel_views(*w_node);
        let logit = self.sigmoid_arg(sig)?;
        let ok = self.tree.node(sig).shape == [dims[1]] && self.tree.node(logit).shape == [dims[1]];
        ok.then_some(ReadSite {
            streams_in: *streams_in,
            logit,
            dims,
        })
    }

    fn scan_retention(&self, id: T, streams: usize) -> Option<(T, f32)> {
        let sh_id = self.peel_views(id);
        if self.tree.root(sh_id) || self.tree.node(sh_id).shape != [streams] {
            return None;
        }
        let Term::Stage(Stage::Shift(bias)) = self.tree.node(sh_id).term else {
            return None;
        };
        let sc_id = self.tree.node(sh_id).args[0];
        let Term::Stage(Stage::Scale(neg_f)) = self.tree.node(sc_id).term else {
            return None;
        };
        if (bias - 1.0).abs() > 1e-6 || self.tree.root(sc_id) {
            return None;
        }
        let neg_id = self.sigmoid_arg(self.tree.node(sc_id).args[0])?;
        let Term::Stage(Stage::Scale(sgn)) = self.tree.node(neg_id).term else {
            return None;
        };
        if self.tree.root(neg_id) || (sgn + 1.0).abs() > 1e-6 {
            return None;
        }
        let logit = self.tree.node(neg_id).args[0];
        (self.tree.node(logit).shape == [streams]).then_some((logit, -neg_f))
    }

    fn scan_write_gate(&self, id: T, streams: usize) -> Option<(T, f32)> {
        let sc_id = self.peel_views(id);
        if self.tree.root(sc_id) || self.tree.node(sc_id).shape != [streams] {
            return None;
        }
        let Term::Stage(Stage::Scale(scale)) = self.tree.node(sc_id).term else {
            return None;
        };
        let logit = self.sigmoid_arg(self.tree.node(sc_id).args[0])?;
        (self.tree.node(logit).shape == [streams]).then_some((logit, scale))
    }

    fn scan_update_src(&self, id: T, rank: usize, rows: usize, dim: usize) -> Option<T> {
        let node = self.tree.node(id);
        if self.tree.root(id) {
            return None;
        }
        let Term::Op(Op::View(View::Expand { axis, .. })) = node.term else {
            return None;
        };
        if axis as usize + 2 != rank {
            return None;
        }
        let mid = node.args[0];
        if self.tree.root(mid)
            || !matches!(
                self.tree.node(mid).term,
                Term::Op(Op::View(View::Reshape(_)))
            )
        {
            return None;
        }
        let src = self.tree.node(mid).args[0];
        let valid =
            self.tree.elements(src) == rows * dim && self.tree.node(src).shape.last() == Some(&dim);
        valid.then_some(src)
    }

    fn scan_write(&self, at: T) -> Option<WriteSite> {
        let node = self.tree.node(at);
        if node.term != Term::Stage(Stage::Add) {
            return None;
        }
        let dims @ [rows, streams, dim] = self.stream_dims(at)?;
        let rank = node.shape.len();
        let &[a, b] = node.args.as_slice() else {
            return None;
        };
        let mul_args = |id: T| -> Option<[T; 2]> {
            let n = self.tree.node(id);
            (!self.tree.root(id) && n.term == Term::Stage(Stage::Mul))
                .then(|| n.args.as_slice().try_into().ok())
                .flatten()
        };
        for [ret_id, upd_id] in [[a, b], [b, a]] {
            let Some([r0, r1]) = mul_args(ret_id) else {
                continue;
            };
            let ret_hit = [[r0, r1], [r1, r0]].into_iter().find_map(|[s, r]| {
                let (logit, forget) = self.scan_retention(r, streams)?;
                (self.tree.node(s).shape == node.shape).then_some((s, logit, forget))
            });
            let Some((streams_in, r_logit, forget)) = ret_hit else {
                continue;
            };
            let Some([u0, u1]) = mul_args(upd_id) else {
                continue;
            };
            let upd_hit = [[u0, u1], [u1, u0]].into_iter().find_map(|[u, w]| {
                let (logit, scale) = self.scan_write_gate(w, streams)?;
                let src = self.scan_update_src(u, rank, rows, dim)?;
                Some((src, logit, scale))
            });
            if let Some((update, w_logit, scale)) = upd_hit {
                return Some(WriteSite {
                    streams_in,
                    update,
                    w_logit,
                    r_logit,
                    dims,
                    gate: GateCfg { scale, forget },
                });
            }
        }
        None
    }

    fn scan_sibling(&self, at: T, mix_t: T, rm: &ReadSite) -> Option<(T, ReadSite, T, f32)> {
        let mut best: Option<(T, ReadSite, T, f32)> = None;
        for &u in self.tree.users(rm.streams_in) {
            if u == mix_t || u.0 >= at.0 {
                continue;
            }
            let Some(rm2) = self.scan_read(u) else {
                continue;
            };
            if rm2.streams_in != rm.streams_in || rm2.dims != rm.dims {
                continue;
            }
            for &v in self.tree.users(u) {
                if v.0 >= at.0 {
                    continue;
                }
                let Term::Stage(Stage::RmsNorm { eps }) = self.tree.node(v).term else {
                    continue;
                };
                if self.tree.node(v).args[0] != u {
                    continue;
                }
                let gain = self.peel_views(self.tree.node(v).args[1]);
                if self.tree.node(gain).shape == [rm.dims[2]]
                    && best.as_ref().is_none_or(|b| v.0 > b.0.0)
                {
                    best = Some((v, rm2, gain, eps));
                }
            }
        }
        best
    }

    fn push_fused(&self, out: &mut Vec<Draft>, at: T, mix_t: T, rm: &ReadSite, g_eps: (T, f32)) {
        let Some(wm) = self.scan_write(rm.streams_in) else {
            return;
        };
        if wm.dims != rm.dims {
            return;
        }
        let [rows, streams, dim] = rm.dims;
        let emit = self.tree.root(rm.streams_in);
        let r1 = [
            wm.streams_in,
            wm.update,
            wm.w_logit,
            wm.r_logit,
            rm.logit,
            g_eps.0,
        ];
        let step = |op, ins: &[T], outs: &[T]| {
            let step = IntelWide {
                op,
                rows,
                streams,
                dim,
                mask: self.bf16_bits(ins, outs)?,
            };
            step.fits().then_some(step)
        };
        let o1: &[T] = if emit { &[at, rm.streams_in] } else { &[at] };
        if let Some(k1) = step(WideOp::WrNorm(wm.gate, g_eps.1, emit), &r1, o1) {
            let mut d1 = Draft::new(k1, r1, rows * dim).choice(1);
            if emit {
                d1 = d1.also(rm.streams_in, rows * streams * dim);
            }
            out.push(d1);
        }
        let Some((sib_norm, sib_rm, sib_gain, sib_eps)) = self.scan_sibling(at, mix_t, rm) else {
            return;
        };
        let r2 = [
            wm.streams_in,
            wm.update,
            wm.w_logit,
            wm.r_logit,
            sib_rm.logit,
            sib_gain,
            rm.logit,
            g_eps.0,
        ];
        let o2: &[T] = if emit {
            &[at, sib_norm, rm.streams_in]
        } else {
            &[at, sib_norm]
        };
        if let Some(k2) = step(WideOp::WrNorm2(wm.gate, sib_eps, g_eps.1, emit), &r2, o2) {
            let mut d2 = Draft::new(k2, r2, rows * dim)
                .choice(2)
                .also(sib_norm, rows * dim);
            if emit {
                d2 = d2.also(rm.streams_in, rows * streams * dim);
            }
            out.push(d2);
        }
    }

    fn propose_at(&self, at: T) -> Option<Vec<Draft>> {
        let node = self.tree.node(at);
        let Term::Stage(Stage::RmsNorm { eps }) = node.term else {
            return None;
        };
        let mix_t = node.args[0];
        if self.tree.root(mix_t) {
            return None;
        }
        let gain = self.peel_views(node.args[1]);
        let rm = self.scan_read(mix_t)?;
        let [rows, streams, dim] = rm.dims;
        if !wide_enabled(self.tree, rows) || self.tree.node(gain).shape != [dim] {
            return None;
        }
        let mut drafts = Vec::with_capacity(3);
        self.push_fused(&mut drafts, at, mix_t, &rm, (gain, eps));
        let reads = [rm.streams_in, rm.logit, gain];
        let mask = self.bf16_bits(&reads, &[at])?;
        let kern = IntelWide {
            op: WideOp::ReadNorm(eps),
            rows,
            streams,
            dim,
            mask,
        };
        drafts.push(Draft::new(kern, reads, rows * dim));
        Some(drafts)
    }
}

fn propose_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    WideScan { tree }.propose_at(at)
}

tessera_device::device_rule!(INTEL_LACKS, "intel_wide_residual", propose_wide);
