use super::{Early, Tune, Wave};
use tessera_kernel_registry::{Knobs, Target};
use tessera_steps::{Crossing, Kernel, KernelRef, Launch, Plan, Ring, Slot, Source, Step};

/// Buffer, first piece and pieces read around each wave.
fn reads(knobs: &[&str]) -> [[Vec<(u32, usize, usize)>; 2]; 5] {
    let mut k = Knobs::default();
    knobs.iter().for_each(|knob| k.parse(knob).unwrap());
    let wave = |begins, idle, whole: &[Slot]| Wave {
        begins,
        sums: idle == 8,
        idle,
        whole: whole.to_vec(),
    };
    // Matrices of 4 MB and 1 MB.
    let (a, b) = (Slot::floats(1, 1 << 20), Slot::floats(2, 1 << 18));
    let (wait, sum, last) = (wave(0, 4, &[]), wave(1, 8, &[]), wave(5, 4, &[]));
    let target = Target { rows: 1, chip: "" };
    let mut early = Early {
        tune: Tune::at(&k, target),
        waves: vec![wait, sum, wave(2, 0, &[a]), last, wave(6, 0, &[b, b])],
        done: Default::default(),
    };
    [0, 1, 2, 3, 6].map(|at| {
        early.around(at).map(|read| {
            let parts = read.map(|r| r.parts).unwrap_or_default();
            parts.iter().map(|p| (p.0.buffer, p.1, p.2)).collect()
        })
    })
}

#[test]
fn waits_read_ahead() {
    let none = || [vec![], vec![]];
    // Behind the first wave, then in front of its sum.
    let both = [vec![(1, 0, 1024)], vec![(1, 1024, 1024), (2, 0, 512)]];
    assert_eq!(reads(&[]), [none(), both, none(), none(), none()]);
    // One wave ahead only.
    let near = reads(&["intel_prefetch:share=8", "intel_prefetch:reach=1"]);
    let [sum, last] = [[vec![], vec![(1, 0, 2048)]], [vec![(2, 0, 1024)], vec![]]];
    assert_eq!(near, [none(), sum, none(), none(), last]);
}

/// Threads and wait of each wave, a crossing step each.
fn setting(rows: u64, chip: &str, knobs: &str, rings: &[Ring]) -> Option<(usize, Vec<usize>)> {
    let mut k = Knobs::default();
    for knob in knobs.split_whitespace() {
        k.parse(&format!("intel_prefetch:{knob}")).unwrap();
    }
    let slot = Slot::floats(0, 4);
    let step = |ring: &Ring| Step::new(KernelRef::new(Crossed(*ring)), "", vec![slot], slot);
    let steps: Vec<Step> = rings.iter().map(step).collect();
    let steps: Vec<&Step> = steps.iter().collect();
    let cuts = vec![true; steps.len()];
    let early = Early::new(&k, Target { rows, chip }, &Plan::default(), &steps, &cuts)?;
    let waits = early.waves.iter().map(|w| w.idle).collect();
    Some((early.tune.threads(), waits))
}

/// One switch, and the step's rows choose the rest.
#[test]
fn rows_choose_reads() {
    let sums = [Ring::Full; 8];
    let on = |threads, us| Some((threads, vec![us; 8]));
    for rows in 1..=65 {
        for (chip, knobs) in [("0xe20b", ""), ("0xe223", "on=0")] {
            assert_eq!(setting(rows, chip, knobs, &sums), None, "{rows} rows");
        }
        let want = if rows <= 24 { on(256, 14) } else { None };
        assert_eq!(setting(rows, "0xe223", "", &sums), want, "{rows} rows");
        let other = if rows <= 64 { on(128, 8) } else { None };
        assert_eq!(setting(rows, "0xe20b", "on=1", &sums), other, "{rows} rows");
    }
    // A plan without rows says 0.
    assert_eq!(setting(0, "0xe223", "", &sums), None);
    // Knobs set by hand win.
    let own = "max_rows=48 threads=64 sum_us=5";
    assert_eq!(setting(48, "0xe223", own, &sums), on(64, 5));
}

/// Drafts have few sums, and copies end too soon.
#[test]
fn drafts_read_late() {
    let (add, copy) = (Ring::Full, Ring::Half);
    let on = |rings: &[Ring]| setting(4, "0xe223", "", rings).map(|s| s.1);
    assert_eq!(on(&[copy, add, add, add]), None);
    assert_eq!(on(&[[add; 7], [copy; 7]].concat()), None);
    let waits = [vec![14; 8], vec![0]].concat();
    assert_eq!(on(&[vec![add; 8], vec![copy]].concat()), Some(waits));
}

/// Four values that go round the cards.
#[derive(Debug)]
struct Crossed(Ring);

impl Kernel for Crossed {
    fn name(&self) -> &'static str {
        "crossed"
    }
    fn source(&self) -> Source {
        unreachable!("a test without a compiler")
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
    fn crossing(&self) -> Option<Crossing> {
        let ring = self.0;
        Some(Crossing { ring, len: 4 })
    }
}
