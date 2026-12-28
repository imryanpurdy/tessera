//! Integration, interpreter parity, and card tests for `intel_conv_tri`.

use std::fmt::Write as _;

use tessera_gpukit::testing;
use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{
    Act, Conv, DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Port,
    Role, Row, Stage, TensorType, View, Weight,
};
use tessera_intel_delta::testutil::conv_tri::{
    CARD_MS, CARD_WIDTHS, CtInterpSeq, CtInterpStep, ct_bf_bits, ct_bf_round, ct_card_graph,
    ct_card_plan, ct_cases_readable, ct_check_interp, ct_kill_probe as run_kill, ct_lower_gate,
    ct_ocloc_gate, ct_parity_gate, ct_prod_invar, ct_run_host,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::{Backend, Keeping, Pick, Settings};
use tessera_rules as _;
use tessera_run_device::open;
use tessera_testkit::graphs::push_node;
use tessera_testkit::max_abs_diff;

struct Rng(u64);

impl Rng {
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                lo + (((self.0 >> 40) as u32) as f32 / ((1u32 << 24) as f32)) * (hi - lo)
            })
            .collect()
    }
}

fn nd(g: &mut Graph, op: Op, args: Vec<NodeId>, shape: Vec<DimExpr>, dt: DType) -> NodeId {
    push_node(g, op, args, TensorType::new(shape, dt))
}

fn add_in(g: &mut Graph, ps: &mut Vec<Port>, role: Role, sh: Vec<DimExpr>, dt: DType) -> NodeId {
    let port = ps.len() as u32;
    let ty = TensorType::new(sh, dt);
    ps.push(Port {
        role,
        ty: ty.clone(),
    });
    push_node(g, Op::Input { entry: 0, port }, vec![], ty)
}

/// Builds a 3-arm `Op::Conv` graph with optional fused `Silu`.
fn conv_graph(seqs: u64, widths: [u64; 3], with_silu: bool) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 8192), Dim::fixed(Seqs, seqs)]);
    let (r, mut ps, f32_dt) = (DimExpr::from(Rows), Vec::with_capacity(5), DType::F32);
    let xs = widths.map(|w| {
        add_in(
            &mut g,
            &mut ps,
            Role::Tokens,
            vec![r.clone(), DimExpr::Const(w)],
            f32_dt,
        )
    });
    let sl = add_in(&mut g, &mut ps, Role::Slots, vec![r.clone()], DType::U32);
    let po = add_in(
        &mut g,
        &mut ps,
        Role::Positions,
        vec![r.clone()],
        DType::U32,
    );
    let mut outs = [NodeId(0); 3];
    for (i, &w) in widths.iter().enumerate() {
        let w_ty = TensorType::new(vec![DimExpr::Const(w), DimExpr::Const(4)], f32_dt);
        g.weights.push(Weight {
            path: vec![PathSeg::Field(format!("conv_w{i}"))],
            ty: w_ty.clone(),
        });
        let wn = push_node(&mut g, Op::Weight(i as u32), vec![], w_ty);
        let ksh = vec![DimExpr::from(Seqs), DimExpr::Const(3), DimExpr::Const(w)];
        g.kept.push(TensorType::new(ksh, f32_dt));
        let sh = vec![r.clone(), DimExpr::Const(w)];
        let conv = Conv {
            dilation: 1,
            state: Some(i as u32),
            tree: false,
        };
        let mut y = nd(
            &mut g,
            Op::Conv(conv),
            vec![xs[i], wn, sl, po],
            sh.clone(),
            f32_dt,
        );
        if with_silu {
            y = nd(
                &mut g,
                Op::Row(Row(vec![Stage::Act(Act::Silu)])),
                vec![y],
                sh,
                f32_dt,
            );
        }
        outs[i] = y;
    }
    let w01 = widths[0] + widths[1];
    let c01 = nd(
        &mut g,
        Op::View(View::Concat),
        vec![outs[0], outs[1]],
        vec![r.clone(), DimExpr::Const(w01)],
        f32_dt,
    );
    let cat = nd(
        &mut g,
        Op::View(View::Concat),
        vec![c01, outs[2]],
        vec![r, DimExpr::Const(w01 + widths[2])],
        f32_dt,
    );
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ps,
        outputs: vec![Output {
            role: Role::Logits,
            node: cat,
        }],
    });
    g
}

fn silu_graph(total: u64) -> Graph {
    let sh = vec![DimExpr::from(Rows), DimExpr::Const(total)];
    let (mut g, mut ps) = (Graph::new(vec![Dim::bounded(Rows, 8192)]), Vec::new());
    let x = add_in(&mut g, &mut ps, Role::Tokens, sh.clone(), DType::F32);
    let y = nd(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![x],
        sh,
        DType::F32,
    );
    let outputs = vec![Output {
        role: Role::Logits,
        node: y,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ps,
        outputs,
    });
    g
}

fn bf_tensor(shape: Vec<usize>, vals: &[f32]) -> Tensor {
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| ct_bf_bits(v).to_le_bytes())
        .collect();
    Tensor::from_bytes(shape, DType::Bf16, &bytes)
}

fn make_weights(w: &[Vec<f32>; 3], widths: [usize; 3], io_bits: u16) -> Vec<Tensor> {
    (0..3)
        .map(|i| {
            let sh = vec![widths[i], 4];
            if ((io_bits >> (3 + i)) & 1) != 0 {
                bf_tensor(sh, &w[i])
            } else {
                Tensor::f32(sh, w[i].clone())
            }
        })
        .collect()
}

struct InterpCtx {
    g_conv: Graph,
    g_silu: Graph,
    ws: Vec<Tensor>,
    widths: [usize; 3],
    io_bits: u16,
}

impl InterpCtx {
    fn new(seqs: usize, widths: [usize; 3], w: &[Vec<f32>; 3], io_bits: u16) -> Self {
        let w64 = widths.map(|n| n as u64);
        Self {
            g_conv: conv_graph(seqs as u64, w64, false),
            g_silu: silu_graph(w64.iter().sum()),
            ws: make_weights(w, widths, io_bits),
            widths,
            io_bits,
        }
    }

    fn eval(&self, store: &mut Store, x: &[Vec<f32>; 3], sl: &[u32], po: &[u32]) -> [Vec<f32>; 3] {
        let (bit, rows, total) = (
            |p: u16| ((self.io_bits >> p) & 1) != 0,
            sl.len(),
            self.widths.iter().sum::<usize>(),
        );
        let mut ins: Vec<_> = (0..3)
            .map(|a| {
                let xv = if bit(a as u16) {
                    x[a].iter().map(|&v| ct_bf_round(v)).collect()
                } else {
                    x[a].clone()
                };
                Tensor::f32(vec![rows, self.widths[a]], xv)
            })
            .collect();
        ins.extend([
            Tensor::u32(vec![rows], sl.to_vec()),
            Tensor::u32(vec![rows], po.to_vec()),
        ]);
        let mut mid = run_kept(&self.g_conv, &self.ws, store, 0, &ins)
            .expect("run_kept conv")
            .remove(0)
            .view()
            .to_f32()
            .expect("conv f32");
        for r in 0..rows {
            let mut off = r * total;
            for a in 0..3 {
                if bit(9 + a as u16) {
                    mid[off..off + self.widths[a]]
                        .iter_mut()
                        .for_each(|v| *v = ct_bf_round(*v));
                }
                off += self.widths[a];
            }
        }
        let cat = run(&self.g_silu, &[], 0, &[Tensor::f32(vec![rows, total], mid)])
            .expect("run silu")
            .remove(0)
            .view()
            .to_f32()
            .expect("silu f32");
        let mut out = self.widths.map(|n| Vec::with_capacity(rows * n));
        for r in 0..rows {
            let mut off = r * total;
            for a in 0..3 {
                let slc = &cat[off..off + self.widths[a]];
                if bit(6 + a as u16) {
                    out[a].extend(slc.iter().map(|&v| ct_bf_round(v)));
                } else {
                    out[a].extend_from_slice(slc);
                }
                off += self.widths[a];
            }
        }
        out
    }
}

fn flatten_arms(arms: &[Vec<f32>; 3], rows: usize, widths: [usize; 3]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * widths.iter().sum::<usize>());
    for r in 0..rows {
        for (a, &w) in widths.iter().enumerate() {
            out.extend_from_slice(&arms[a][r * w..(r + 1) * w]);
        }
    }
    out
}

fn step_rec(
    keeping: Keeping,
    x: [Vec<f32>; 3],
    slots: Vec<u32>,
    positions: Vec<u32>,
    want_out: [Vec<f32>; 3],
    tol: f32,
    expect_fail: bool,
) -> CtInterpStep {
    CtInterpStep {
        rows: slots.len(),
        keeping,
        x,
        slots,
        positions,
        want_out,
        want_st: None,
        tol,
        expect_fail,
    }
}

fn build_seq(seqs: usize, widths: [usize; 3], io_bits: u16, tol: f32, seed: u64) -> CtInterpSeq {
    let mut rng = Rng(seed);
    let w = widths.map(|n| rng.vec(n * 4, -0.7, 0.7));
    let ctx = InterpCtx::new(seqs, widths, &w, io_bits);
    let mut store = Store::default();

    let (s1_sl, s1_po) = (vec![0u32, 1, 0, 2, 1, 0], vec![0u32, 0, 1, 0, 1, 2]);
    let x1 = widths.map(|n| rng.vec(s1_sl.len() * n, -1.2, 1.2));
    let o1 = ctx.eval(&mut store, &x1, &s1_sl, &s1_po);
    if io_bits == 0 {
        let g_full = conv_graph(seqs as u64, widths.map(|n| n as u64), true);
        let ins: Vec<_> = (0..3)
            .map(|a| Tensor::f32(vec![s1_sl.len(), widths[a]], x1[a].clone()))
            .chain([
                Tensor::u32(vec![s1_sl.len()], s1_sl.clone()),
                Tensor::u32(vec![s1_sl.len()], s1_po.clone()),
            ])
            .collect();
        let full = run_kept(&g_full, &ctx.ws, &mut Store::default(), 0, &ins)
            .expect("fused run_kept")
            .remove(0)
            .view()
            .to_f32()
            .expect("fused f32");
        let flat = flatten_arms(&o1, s1_sl.len(), widths);
        assert_eq!(max_abs_diff(&full, &flat), 0.0, "split vs fused interp");
    }

    let (s2_sl, s2_po) = (vec![0u32, 2, 0, 1, 2, 0], vec![3u32, 1, 3, 0, 2, 4]);
    let x2 = widths.map(|n| rng.vec(s2_sl.len() * n, -1.2, 1.2));
    let mut peek_st = store.clone();
    let o2 = ctx.eval(&mut peek_st, &x2, &s2_sl, &s2_po);
    let _ = ctx.eval(&mut store, &x2, &s2_sl, &s2_po);

    let (s3_sl, s3_po) = (vec![0u32, 1, 2, 1], vec![5u32, 1, 3, 2]);
    let x3 = widths.map(|n| rng.vec(s3_sl.len() * n, -1.2, 1.2));
    let o3 = ctx.eval(&mut store, &x3, &s3_sl, &s3_po);

    CtInterpSeq {
        seqs,
        widths,
        io_bits,
        w,
        init_st: None,
        steps: vec![
            step_rec(Keeping::Stores, x1, s1_sl, s1_po, o1, tol, false),
            step_rec(
                Keeping::Peeks,
                x2.clone(),
                s2_sl.clone(),
                s2_po.clone(),
                o2.clone(),
                tol,
                false,
            ),
            step_rec(Keeping::Commits, x2, s2_sl, s2_po, o2, tol, false),
            step_rec(Keeping::Stores, x3, s3_sl, s3_po, o3, tol, false),
        ],
    }
}

fn run_interp() {
    let widths = [64usize, 132, 84];
    let mut rng = Rng(97);
    let (w, x) = (
        widths.map(|n| rng.vec(n * 4, 0.8, 1.5)),
        widths.map(|n| rng.vec(4 * n, 1.0, 2.0)),
    );
    let (sl, po) = (vec![0u32, 1, 0, 2], vec![0u32, 0, 1, 0]);
    let want_mid = InterpCtx::new(3, widths, &w, 0x0e00).eval(&mut Store::default(), &x, &sl, &po);
    let neg_mid = CtInterpSeq {
        seqs: 3,
        widths,
        io_bits: 0,
        w,
        init_st: None,
        steps: vec![step_rec(Keeping::Stores, x, sl, po, want_mid, 1e-3, true)],
    };
    ct_check_interp(&[
        build_seq(3, widths, 0, 1e-5, 17),
        build_seq(3, widths, 0x0fff, 1e-2, 31),
        build_seq(3, widths, 0x01c7, 1e-2, 53),
        neg_mid,
    ]);
}

fn run_card() {
    let settings = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let (seqs, widths) = (4usize, CARD_WIDTHS.map(|w| w as usize));
    let total: usize = widths.iter().sum();

    for bf16 in [false, true] {
        let mut rng = Rng(if bf16 { 701 } else { 509 });
        let max_m = 64;
        let (w, x_all) = (
            widths.map(|n| rng.vec(n * 4, -0.6, 0.6)),
            widths.map(|n| rng.vec(max_m * n, -1.2, 1.2)),
        );
        let (mut slots, mut pos) = (vec![0u32; max_m], vec![5u32; max_m]);
        for r in 1..max_m {
            slots[r] = 1 + ((r as u32 - 1) % 3);
            pos[r] = if r == 7 {
                0
            } else if r == 10 {
                pos[7]
            } else {
                1 + r as u32
            };
        }
        let ctx = InterpCtx::new(seqs, widths, &w, if bf16 { 0x0fc7 } else { 0 });
        let (mut base_store, mut init_st) =
            (Store::default(), widths.map(|n| vec![0.0f32; seqs * 3 * n]));
        for s in 0..seqs {
            for t in 0..3 {
                let px = widths.map(|n| rng.vec(n, -1.0, 1.0));
                for a in 0..3 {
                    let dst = &mut init_st[a][(s * 3 + t) * widths[a]..(s * 3 + t + 1) * widths[a]];
                    for (d, &v) in dst.iter_mut().zip(&px[a]) {
                        *d = if bf16 { ct_bf_round(v) } else { v };
                    }
                }
                let _ = ctx.eval(&mut base_store, &px, &[s as u32], &[t as u32]);
            }
        }
        let init_bytes: Vec<Vec<u8>> = init_st
            .iter()
            .map(|v| v.iter().flat_map(|x| x.to_le_bytes()).collect())
            .collect();
        let g_card = ct_card_graph(seqs as u64, CARD_WIDTHS, bf16, false);
        let (mut ref_row0, mut ref_st0): (Option<Vec<u8>>, Option<Vec<Vec<u8>>>) = (None, None);

        for m in CARD_MS {
            let plan = ct_card_plan(&g_card, m as u64, bf16, false);
            let tri_idx = plan
                .steps
                .iter()
                .position(|s| s.rule == "intel_conv_tri")
                .unwrap();
            let step_bytes = plan.steps[tri_idx].bytes()
                + plan.kept.iter().map(|(_, s)| s.bytes()).sum::<usize>();
            let kept_slots: Vec<_> = plan.kept.iter().map(|&(_, s)| s).collect();
            let entry = plan.steps[tri_idx].kernel.entry().to_string();
            let mut runner = open(plan, &settings).expect("open Intel runner");
            for (i, wt) in ctx.ws.iter().enumerate() {
                runner.load(i as u32, wt.view()).expect("load weight");
            }
            for (slot, bytes) in kept_slots.iter().zip(&init_bytes) {
                runner.held_mut().upload(*slot, bytes).expect("upload kept");
            }
            let x_cur = [0, 1, 2].map(|a| x_all[a][..m * widths[a]].to_vec());
            let ins: Vec<Tensor> = (0..3)
                .map(|a| {
                    let sh = vec![m, widths[a]];
                    if bf16 {
                        bf_tensor(sh, &x_cur[a])
                    } else {
                        Tensor::f32(sh, x_cur[a].clone())
                    }
                })
                .chain([
                    Tensor::u32(vec![m], slots[..m].to_vec()),
                    Tensor::u32(vec![m], pos[..m].to_vec()),
                ])
                .collect();
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let out = runner.run(&views).expect("card run").remove(0);
            let got_row0 = out.bytes()[..total * if bf16 { 2 } else { 4 }].to_vec();
            let mut got_st0 = Vec::with_capacity(3);
            for (a, &slot) in kept_slots.iter().enumerate() {
                let mut buf = vec![0u8; 3 * widths[a] * 4];
                runner.held().download(slot, 0, &mut buf).expect("dl kept");
                got_st0.push(buf);
            }
            match (&ref_row0, &ref_st0) {
                (None, None) => (ref_row0, ref_st0) = (Some(got_row0), Some(got_st0)),
                (Some(r0), Some(s0)) => {
                    assert_eq!(&got_row0, r0, "bf16={bf16} m={m}: row 0 bits differ");
                    assert_eq!(&got_st0, s0, "bf16={bf16} m={m}: slot 0 kept bits differ");
                }
                _ => unreachable!(),
            }
            let want_arms = ctx.eval(&mut base_store.clone(), &x_cur, &slots[..m], &pos[..m]);
            let want = flatten_arms(&want_arms, m, widths);
            let diff = max_abs_diff(&out.view().to_f32().expect("out f32"), &want);
            let tol = if bf16 { 2e-2 } else { 1e-4 };
            assert!(diff <= tol, "bf16={bf16} m={m}: max_abs={diff} > {tol}");
            if matches!(m, 1 | 16 | 64) {
                let _ = runner.repeat(tri_idx, 5).expect("warmup");
                let us = runner.repeat(tri_idx, 50).expect("bench") * 1e6;
                println!(
                    "{entry} bf16={bf16} m={m:4}: {us:.1} us/launch, {:.1} GB/s, max_abs={diff:.2e} PASS",
                    (step_bytes as f64) / (us * 1e3)
                );
            }
        }
    }
}

/// Verifies bit-exact serial output and history across batch sizes.
fn run_row_inv() {
    let mut drv = String::new();
    for (id, &(bits, seed)) in [(0u16, 101u64), (0x0fff, 211), (0x01c7, 307)]
        .iter()
        .enumerate()
    {
        let (seqs, w, p) = (4usize, [64usize, 132, 84], format!("iv{id}"));
        let peeks = usize::from(bits) | (1usize << 12);
        let flags = peeks | (1usize << 13);
        let bit = |off: u16, i: usize| u32::from(((bits >> (off + i as u16)) & 1) != 0);
        let (xb, wb, ob) = (
            [0, 1, 2].map(|i| bit(0, i)),
            [0, 1, 2].map(|i| bit(3, i)),
            [0, 1, 2].map(|i| bit(6, i)),
        );
        let _ = writeln!(
            drv,
            "static int run_{p}(void) {{
    const uint ms[9]={{1u,2u,3u,4u,5u,8u,16u,64u,65u}}, wn[3]={{{}u,{}u,{}u}}, xb[3]={{{}u,{}u,{}u}}, wb[3]={{{}u,{}u,{}u}}, ob[3]={{{}u,{}u,{}u}};
    uint sl[65], po[65]; sl[0]=0u; po[0]=5u; for(uint r=1u;r<65u;r++){{ sl[r]=1u+((r-1u)%3u); po[r]=1u+r; }}
    unsigned long long rng={seed}ULL; void *xs[3],*ws[3],*os[3]; float *ss[3],*ks[3]; uchar *ro[3],*rs[3],*r64[3],*k64[3]; size_t rb[3],sb[3],ab[3];
    for(int a=0;a<3;a++){{
        rb[a]=(size_t)wn[a]*(ob[a]?2ULL:4ULL); sb[a]=(size_t)3ULL*wn[a]*4ULL; ab[a]=(size_t){seqs}ULL*sb[a];
        xs[a]=malloc(65ULL*wn[a]*(xb[a]?2ULL:4ULL)); ws[a]=malloc(4ULL*wn[a]*(wb[a]?2ULL:4ULL)); ss[a]=(float*)malloc(ab[a]); ks[a]=(float*)malloc(ab[a]);
        os[a]=calloc(65ULL*rb[a],1); ro[a]=(uchar*)calloc(rb[a],1); rs[a]=(uchar*)calloc(sb[a],1); r64[a]=(uchar*)calloc(64ULL*rb[a],1); k64[a]=(uchar*)calloc(ab[a],1);
        for(size_t i=0;i<65ULL*wn[a];i++){{ rng=rng*6364136223846793005ULL+1ULL; float v=-1.2f+((float)((uint)(rng>>40))/16777216.0f)*2.4f; if(xb[a])((ushort*)xs[a])[i]=ct_f2bf_h(v); else ((float*)xs[a])[i]=v; }}
        for(size_t i=0;i<4ULL*wn[a];i++){{ rng=rng*6364136223846793005ULL+1ULL; float v=-0.6f+((float)((uint)(rng>>40))/16777216.0f)*1.2f; if(wb[a])((ushort*)ws[a])[i]=ct_f2bf_h(v); else ((float*)ws[a])[i]=v; }}
        for(size_t i=0;i<(size_t){seqs}*3ULL*wn[a];i++){{ rng=rng*6364136223846793005ULL+1ULL; ss[a][i]=-1.0f+((float)((uint)(rng>>40))/16777216.0f)*2.0f; }}
    }}
    const void *cx[3]={{xs[0],xs[1],xs[2]}}, *cw[3]={{ws[0],ws[1],ws[2]}}; const float *cs[3]={{ss[0],ss[1],ss[2]}}; int fail=0;
    for(int t=0;t<9 && !fail;t++){{
        for(int a=0;a<3;a++){{ memset(os[a],0,65ULL*rb[a]); memcpy(ks[a],ss[a],ab[a]); }}
        launch_ct(cx,cw,sl,po,cs,os,ks,{seqs}u,wn,ms[t],{flags}u);
        for(int a=0;a<3;a++){{
            if(t==0){{ memcpy(ro[a],os[a],rb[a]); memcpy(rs[a],ks[a],sb[a]); }} else if(memcmp(ro[a],os[a],rb[a])||memcmp(rs[a],ks[a],sb[a])) fail=1;
            if(t==7){{ memcpy(r64[a],os[a],64ULL*rb[a]); memcpy(k64[a],ks[a],ab[a]); }}
            if(t==8 && (memcmp(r64[a],os[a],64ULL*rb[a])||memcmp(k64[a],ks[a],sb[a])||memcmp(k64[a]+2ULL*sb[a],((uchar*)ks[a])+2ULL*sb[a],2ULL*sb[a]))) fail=2;
        }}
        /* Peeking keeps every output bit and leaves the history. */
        uchar *u[3]; int moved=1, kept=1;
        for(int a=0;a<3;a++){{ size_t n=ms[t]*rb[a]; moved&=memcmp(ks[a],ss[a],ab[a])!=0; u[a]=(uchar*)malloc(n); memcpy(u[a],os[a],n); memset(os[a],0,n); memcpy(ks[a],ss[a],ab[a]); }}
        launch_ct(cx,cw,sl,po,cs,os,ks,{seqs}u,wn,ms[t],{peeks}u);
        for(int a=0;a<3;a++){{ kept&=!memcmp(u[a],os[a],ms[t]*rb[a])&&!memcmp(ks[a],ss[a],ab[a]); free(u[a]); }}
        if(!moved||!kept){{ fprintf(stderr,\"{p} rows=%u: moved %d, kept %d\\n\",ms[t],moved,kept); fail=4; }}
    }}
    ((uchar*)xs[1])[1]^=0x40u; for(int a=0;a<3;a++) memcpy(ks[a],ss[a],ab[a]);
    launch_ct(cx,cw,sl,po,cs,os,ks,{seqs}u,wn,4u,{flags}u);
    if(memcmp(ro[1],os[1],rb[1])==0 && memcmp(rs[1],ks[1],sb[1])==0) fail=3;
    for(int a=0;a<3;a++){{ free(xs[a]);free(ws[a]);free(ss[a]);free(ks[a]);free(os[a]);free(ro[a]);free(rs[a]);free(r64[a]);free(k64[a]); }}
    return fail;
}}",
            w[0], w[1], w[2], xb[0], xb[1], xb[2], wb[0], wb[1], wb[2], ob[0], ob[1], ob[2],
        );
    }
    drv.push_str("int main(void) { return run_iv0() || run_iv1() || run_iv2(); }\n");
    ct_run_host("ct_row_inv", &drv);
}

#[test]
fn ct_suite() {
    ct_lower_gate();
    ct_prod_invar();
    ct_cases_readable();
    ct_ocloc_gate();
    ct_parity_gate();
    run_row_inv();
    run_interp();
}

#[test]
fn ct_kill_probe() {
    run_kill();
}

#[test]
fn matches_on_card() {
    if testing::intel_requested() {
        testing::require_gpu();
        run_card();
    } else {
        println!("skipped without a card");
    }
}
