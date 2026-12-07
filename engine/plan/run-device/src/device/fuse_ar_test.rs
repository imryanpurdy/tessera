use super::fuse_ar::{bind_args, check_add_norm, check_hc_post, direct_slot, slot_dead_after};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kernels::AllReduce;
use tessera_lower::{
    Arg, ByBackend, Extent, Kernel, KernelRef, Launch, Needs, Output, Plan, Resident, Slot, Source,
    Step,
};
use tessera_mem::DType;

#[derive(Clone, Debug)]
struct K(&'static str);
impl Kernel for K {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::from_fn(|_| ""),
            entry: self.0,
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        vec![]
    }
    fn needs(&self) -> Needs {
        Needs::text()
    }
    fn resident(&self) -> Option<Resident> {
        None
    }
}

fn st(r: &[Slot], w: Slot, a: &[Slot], k: &'static str) -> Step {
    let kr = if k.is_empty() {
        KernelRef::new(AllReduce {
            len: w.len,
            wire: DType::F32,
            bf16: w.form.name() == "bf16",
        })
    } else {
        KernelRef::new(K(k))
    };
    Step {
        kernel: kr,
        rule: "t",
        site: None,
        reads: r.into(),
        write: w,
        also: a.into(),
        covers: vec![],
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    }
}

fn pl(steps: Vec<Step>, o: Option<Slot>) -> Plan {
    Plan {
        outputs: o
            .map(|slot| Output {
                slot,
                shape: vec![6144],
            })
            .into_iter()
            .collect(),
        steps,
        ..Default::default()
    }
}

#[test]
fn fuse_ar_checks() {
    let [s0, s1, s2, s3] = [0, 1, 2, 3].map(|b| Slot::floats(b, 6144));
    let (sm0, sm3) = (Slot::floats(0, 2048), Slot::floats(3, 2048));
    let tl = Slot {
        offset: 8192,
        len: 4096,
        ..s1
    };
    let (b0, b1) = (st(&[s1, s2], s3, &[s2], ""), st(&[s3], sm0, &[], ""));
    let a = pl(
        vec![st(&[s1, s2], s1, &[s2], ""), st(&[s1], s3, &[], "")],
        Some(s1),
    );
    let b = pl(vec![b0.clone(), b1.clone(), st(&[sm0], sm3, &[], "")], None);
    let c = pl(
        vec![b0, b1, st(&[tl], Slot::floats(3, 4096), &[], "")],
        None,
    );
    assert!(slot_dead_after(&a, 0, s1));
    assert!(slot_dead_after(&b, 0, s1));
    assert!(!slot_dead_after(&c, 0, s1));
    let v = [1, 6144, 1e-5f32.to_bits()];
    let p = pl(
        vec![st(&[s0], s1, &[], ""), st(&[s1, s2], s3, &[], "block_norm")],
        None,
    );
    let g = check_add_norm(&p, &p.steps[0], 1, &p.steps[1], &v, |s| {
        s.buffer as u64 + 10
    })
    .unwrap();
    assert_eq!(
        (g.from, g.resid, g.weight, g.out, g.rows, g.width),
        (10, 0, 12, 13, 1, 6144)
    );
    let p_id = |s: Slot| s.buffer as u64;
    let bad = st(&[s1, Slot::floats(2, 2048)], s3, &[], "lane_norm");
    assert!(check_add_norm(&p, &p.steps[0], 1, &bad, &v, p_id).is_none());
    let live = pl(p.steps, Some(s1));
    assert!(check_add_norm(&live, &live.steps[0], 1, &live.steps[1], &v, p_id).is_none());
    let slot = |b, w, bf16| Slot {
        form: if bf16 { BF16_FORM } else { F32_FORM },
        ..Slot::floats(b, w)
    };
    let alias = |w, bf16, save| {
        let [s0, s1, s2, s3, s4] = [0, 1, 2, 3, 4].map(|b| slot(b, w, bf16));
        let p = pl(
            vec![
                st(&[s0], s1, &[], ""),
                st(&[s1, s2, s3], s4, &[save], "block_add_norm_save"),
            ],
            None,
        );
        check_add_norm(&p, &p.steps[0], 1, &p.steps[1], &[1, w as u32, v[2]], p_id)
    };
    let r = slot(2, 8256, true);
    assert!(alias(8256, true, r).is_none());
    assert!(alias(8256, true, Slot { offset: 64, ..r }).is_none());
    assert!(alias(8256, true, slot(5, 8256, true)).is_some());
    assert!(alias(8192, true, slot(2, 8192, true)).is_some());
    assert!(alias(8256, false, slot(2, 8256, false)).is_some());

    // The fused kernel re-reads src while writing out and save, so either
    // overlapping src corrupts the r == me summand.
    let v_full = [1, 6144, v[2]];
    let over_src = pl(
        vec![
            st(&[s0], s1, &[], ""),
            st(
                &[s1, s2, s3],
                s0,
                &[Slot::floats(4, 6144)],
                "block_add_norm_save",
            ),
        ],
        None,
    );
    assert!(
        check_add_norm(
            &over_src,
            &over_src.steps[0],
            1,
            &over_src.steps[1],
            &v_full,
            p_id
        )
        .is_none()
    );
    let save_src = pl(
        vec![
            st(&[s0], s1, &[], ""),
            st(
                &[s1, s2, s3],
                Slot::floats(4, 6144),
                &[s0],
                "block_add_norm_save",
            ),
        ],
        None,
    );
    assert!(
        check_add_norm(
            &save_src,
            &save_src.steps[0],
            1,
            &save_src.steps[1],
            &v_full,
            p_id
        )
        .is_none()
    );

    // Three-slot direct schedule avoids consecutive and wrap-around reuse.
    for count in [2usize, 3, 4, 5, 17, 278] {
        let sched: Vec<usize> = (0..count).map(|i| direct_slot(i, count)).collect();
        for w in sched.windows(2) {
            assert_ne!(w[0], w[1]);
        }
        assert_ne!(sched[count - 1], sched[0]);
        assert!(sched.iter().all(|&s| s < 3));
    }
    let target = Slot {
        offset: 64,
        form: BF16_FORM,
        ..Slot::floats(1, 128)
    };
    let other = Slot::floats(2, 64);
    let args = [
        Arg::Buffer(other, Extent::Fixed(0)),
        Arg::Buffer(target, Extent::Fixed(16)),
    ];
    let bound = bind_args(
        &args,
        Some((target, 0x8000_0000)),
        |s| (s.buffer as u64 + 1) * 0x1000,
        |s| s.buffer as u64,
    )
    .unwrap();
    let ptrs: Vec<u64> = bound
        .bound()
        .map(|b| match b {
            tessera_gpukit::launch::Bound::Pointer(p) => p,
            _ => panic!("expected Pointer"),
        })
        .collect();
    assert_eq!(ptrs, vec![0x3000, 0x8000_0000 + 32]);
}

#[test]
fn fuse_ar_hc_post_requires_vec4_hidden() {
    let slot = |b, w, bf16| Slot {
        form: if bf16 { BF16_FORM } else { F32_FORM },
        ..Slot::floats(b, w)
    };
    let ptr = |s: Slot| s.buffer as u64 + 10;
    let hc = 4usize;
    let case = |hidden: usize| {
        let (src, ar) = (slot(0, hidden, false), slot(1, hidden, false));
        let (hyper, inj, out) = (
            slot(2, hc * hidden, false),
            slot(3, hc, false),
            slot(4, hc * hidden, false),
        );
        let p = pl(
            vec![
                st(&[src], ar, &[], ""),
                st(&[hyper, ar, inj], out, &[], "intel_hc_post"),
            ],
            None,
        );
        (p, [1u32, hc as u32, hidden as u32])
    };
    // A whole number of vec4 columns: the layout the fused consumer reads.
    let (p, vals) = case(6144);
    assert_eq!(
        check_hc_post(&p, &p.steps[0], 1, &p.steps[1], &vals, ptr).map(|g| g.hidden),
        Some(6144)
    );
    // `hidden % 4 != 0` declines so the planner and `P2p::launch_hc_post`
    // agree: the fused peer read would reinterpret the f32 tail the push
    // wrote, so the plan keeps the unfused all-reduce plus separate post-mix.
    let (p, vals) = case(6143);
    assert!(check_hc_post(&p, &p.steps[0], 1, &p.steps[1], &vals, ptr).is_none());
    let (p, vals) = case(1);
    assert!(check_hc_post(&p, &p.steps[0], 1, &p.steps[1], &vals, ptr).is_none());
}

#[test]
fn fuse_ar_hc_post_checks() {
    let slot = |b, w, bf16| Slot {
        form: if bf16 { BF16_FORM } else { F32_FORM },
        ..Slot::floats(b, w)
    };
    let (hidden, hc) = (6144usize, 4usize);
    let vals = [1u32, hc as u32, hidden as u32];
    let ptr = |s: Slot| s.buffer as u64 + 10;
    let case = |hyper_b, y_b, inj_b, out_b| {
        let src = slot(0, hidden, y_b);
        let ar = slot(1, hidden, y_b);
        let hyper = slot(2, hc * hidden, hyper_b);
        let inj = slot(3, hc, inj_b);
        let out = slot(4, hc * hidden, out_b);
        let p = pl(
            vec![
                st(&[src], ar, &[], ""),
                st(&[hyper, ar, inj], out, &[], "intel_hc_post"),
            ],
            None,
        );
        (p, (src, hyper, inj, out))
    };
    // Uniform f32: flags 0, three counts.
    let (p, (_, _, _, _)) = case(false, false, false, false);
    let g = check_hc_post(&p, &p.steps[0], 1, &p.steps[1], &vals, ptr).unwrap();
    assert_eq!(
        (
            g.from, g.hyper, g.inj, g.out, g.rows, g.hc, g.hidden, g.flags, g.io_bf16, g.wire
        ),
        (10, 12, 13, 14, 1, hc, hidden, 0, false, DType::F32)
    );
    // Uniform bf16: flags 0xF, three counts.
    let (p, _) = case(true, true, true, true);
    let g = check_hc_post(&p, &p.steps[0], 1, &p.steps[1], &vals, ptr).unwrap();
    assert_eq!((g.flags, g.io_bf16), (0xF, true));
    // Mixed hyper/out bf16 over f32 injection needs the flags argument.
    let (p, _) = case(true, true, false, true);
    assert!(check_hc_post(&p, &p.steps[0], 1, &p.steps[1], &vals, ptr).is_none());
    let mut four = vals.to_vec();
    four.push(0b1011);
    let g = check_hc_post(&p, &p.steps[0], 1, &p.steps[1], &four, ptr).unwrap();
    assert_eq!(g.flags, 0b1011);
    four[3] = 0;
    assert!(check_hc_post(&p, &p.steps[0], 1, &p.steps[1], &four, ptr).is_none());
    // y must be the all-reduce output slot.
    let (p, (src, hyper, inj, out)) = case(false, false, false, false);
    let swapped = st(&[hyper, inj, src], out, &[], "intel_hc_post");
    assert!(check_hc_post(&p, &p.steps[0], 1, &swapped, &vals, ptr).is_none());
    // inj written through the same slot as out would corrupt later lanes.
    let inj_alias = Slot {
        buffer: 4,
        offset: 0,
        len: hc,
        ..inj
    };
    let aliased = st(
        &[hyper, Slot::floats(1, hidden), inj_alias],
        out,
        &[],
        "intel_hc_post",
    );
    assert!(check_hc_post(&p, &p.steps[0], 1, &aliased, &vals, ptr).is_none());
    // out overlapping the all-reduce source corrupts the fused re-read of
    // the r == me summand, which the unfused consumer never does.
    let over_src = st(
        &[hyper, Slot::floats(1, hidden), inj],
        src,
        &[],
        "intel_hc_post",
    );
    assert!(check_hc_post(&p, &p.steps[0], 1, &over_src, &vals, ptr).is_none());
    // Counts must describe the all-reduce output exactly.
    assert!(
        check_hc_post(
            &p,
            &p.steps[0],
            1,
            &p.steps[1],
            &[1, hc as u32, hidden as u32 - 4],
            ptr
        )
        .is_none()
    );
    assert!(
        check_hc_post(
            &p,
            &p.steps[0],
            1,
            &p.steps[1],
            &[1, hc as u32 + 1, hidden as u32],
            ptr
        )
        .is_none()
    );
    // A plain hc_post (not the Intel fused entry) never matches.
    let other = st(&[hyper, Slot::floats(1, hidden), inj], out, &[], "hc_post");
    assert!(check_hc_post(&p, &p.steps[0], 1, &other, &vals, ptr).is_none());
    // A live all-reduce output blocks the fold.
    let live = pl(p.steps, Some(Slot::floats(1, hidden)));
    assert!(check_hc_post(&live, &live.steps[0], 1, &live.steps[1], &vals, ptr).is_none());
}
