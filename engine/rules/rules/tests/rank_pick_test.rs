//! Logits stay whole from the head to each pick.

use tessera_rules as _;

use tessera_graph::DimName::{EditWords, Hidden, Rows, Vocab, VocabWords};
use tessera_graph::{DType, Dim, Graph, Parts, PathSeg, TensorType};
use tessera_graph_passes::{MoeShard, shard_with};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cluster, Device, Pins, Platform, Site, Wants, ZoneKind, lower_upto};
use tessera_run::{Loopback, testing::host};
use tessera_trace::{EntryKind, Model, Port, Role, mask_port, pick};

const RANKS: u32 = 4;
const VOCAB: usize = 64;

/// How a head splits, and whether a mask follows it.
#[derive(Clone, Copy, Debug)]
struct Case {
    by_inputs: bool,
    masked: bool,
}

/// One head over the ranks, with narrow wires.
fn head(case: Case) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, 4),
        Dim::fixed(Hidden, 4),
        Dim::fixed(Vocab, VOCAB as u64),
    ];
    if case.masked {
        let words = VOCAB.div_ceil(32) as u64;
        dims.extend([Dim::fixed(VocabWords, words), Dim::fixed(EditWords, 0)]);
    }
    let m = Model::new(dims);
    let hidden = |role| Port {
        role,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let path = [PathSeg::Field("head".into())];
    let w = m.weight(&path, TensorType::new([Vocab, Hidden], DType::F32));
    let (x, bits) = if case.masked {
        let [x, bits] = m.entry(EntryKind::Step, [hidden(Role::Taps), mask_port()]);
        (x, Some(bits))
    } else {
        let [x] = m.entry(EntryKind::Step, [hidden(Role::Taps)]);
        (x, None)
    };
    let mut g = pick(&m, &x.matmul_rows(&w), bits.as_ref(), None);
    if case.by_inputs {
        // A draft over fewer rows splits the head by inputs.
        let [h] = m.entry(EntryKind::Forward, [hidden(Role::Taps)]);
        let draft = h.matmul_rows(&w.slice(0, 0u64, 32u64));
        g = m.finish([(Role::Logits, &draft)]);
    }
    let any = |_: u32, _: &[usize], _: usize, _: usize| true;
    let parts = Parts::even(RANKS as usize);
    let split = shard_with(&g, &parts, &any, MoeShard::Ep, 1).unwrap();
    split.graph.wired(DType::Bf16)
}

/// The token and the logits the ranks agree on.
fn picked(case: Case, near: [(usize, [f32; 4]); 2], pins: &Pins) -> (usize, Vec<f32>) {
    let g = head(case);
    let cluster = Cluster::mesh(RANKS as usize, ZoneKind::Cpu);
    let device = Device::guess(&host()).pinned(pins.clone()).zoned(cluster);
    let device = device.ranked((0..RANKS).collect());
    let mut rows = vec![0.0; VOCAB * 4];
    for (id, row) in near {
        rows[id * 4..][..4].copy_from_slice(&row);
    }
    let rows = Tensor::f32(vec![VOCAB, 4], rows);
    let x = Tensor::f32(vec![1, 4], vec![1.0; 4]);
    let bits = Tensor::u32(vec![1, 2], vec![u32::MAX; 2]);
    let inputs = [x.view(), bits.view()];
    let run = |role| {
        let wants = Wants::role(&g, 0, role);
        let plan = |rank| {
            let device = device.clone().as_rank(rank);
            lower_upto(&g, 0, wants, &[(Rows, 1)], &[], &device).unwrap()
        };
        let plans: Vec<_> = (0..RANKS).map(plan).collect();
        let mut ranks = Loopback::open(&plans, &host()).unwrap();
        ranks.load(0, rows.view()).unwrap();
        ranks.run(&inputs[..1 + usize::from(case.masked)]).unwrap()
    };
    let (token, logits) = (run(Role::Tokens), run(Role::Logits));
    let token = token[0].indices().unwrap()[0];
    (token, logits[0].floats().unwrap().to_vec())
}

#[test]
fn ties_pick_best() {
    let narrow = Pins::default().activations(BF16_FORM);
    let pinned = narrow.clone().site(Site::Pick, F32_FORM);
    // Ranks 0 and 2 hold logits 0.01 or 0.02 apart.
    let whole = [(5, [20.0, 0.0, 0.0, 0.0]), (40, [20.01, 0.0, 0.0, 0.0])];
    let parts = [(5, [5.0, 5.0, 5.0, 5.02]), (40, [5.01; 4])];
    for (by_inputs, near) in [(false, whole), (true, parts)] {
        for masked in [false, true] {
            let case = Case { by_inputs, masked };
            let (token, logits) = picked(case, near, &pinned);
            assert_eq!(token, 40, "{case:?}");
            for (id, row) in near {
                let gap = logits[id] - row.iter().sum::<f32>();
                assert!(gap.abs() < 1e-4, "{case:?}: {id} is {gap} off");
            }
            // Control: rounded logits pick the lower one.
            let (token, _) = picked(case, near, &narrow);
            assert_eq!(token, 5, "{case:?}");
        }
    }
}

#[test]
fn exact_by_chip() {
    let (by_inputs, masked) = (false, false);
    let g = head(Case { by_inputs, masked });
    for (backend, chip, want) in [("intel", "0xe223", Some("f32")), ("cuda", "sm_121", None)] {
        let platform = Platform::preset(backend, chip).expect("chip preset");
        let pins = Device::default().on(platform).stored_pins(&g, &[]);
        let form = pins.site_form(Site::Pick).map(|f| f.name());
        assert_eq!(form, want, "{chip}");
    }
}
