//! Runs one sparse-attention pick's launches on a CPU.

mod bound;
mod card;
mod gate;
mod halves;
mod host;
mod parity;
mod times;
mod turns;

pub use bound::{bounds_agree, broken_bounds_fail, mixed_rows_agree, samples_agree};
pub use card::{card_pages, card_parity};
pub use gate::{compile_gate, plan_gate};
pub use halves::{card_halves, halves_split};
pub use parity::{broken_kernels_fail, edges_agree, forms_agree, matches_interpreter, rows_agree};
pub use times::{card_times, faults_show, host_picks};
pub use turns::{Keys, LONG, SHORT, card_bounds, scores_arrive};

use std::process::Command;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, Hidden, Picks, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, Backend, Device, Launch, Pins, Plan, Platform, Shape, Source, Step, Wants, lower_upto,
};
use tessera_testkit::Scratch;
use tessera_trace::Model;

/// Key and float forms the kernel reads.
pub(crate) const FORMS: [(&dyn Stored, &dyn Stored); 3] = [
    (FP8_FORM, BF16_FORM),
    (FP8_FORM, F32_FORM),
    (BF16_FORM, BF16_FORM),
];
/// Factor on the queries and weights of a card's plan.
pub(crate) const GIVEN: f32 = -1.0;
pub(crate) const HEADS: usize = 4;
pub(crate) const DIM: usize = 128;

fn port<const N: usize>(role: Role, axes: [DimName; N], dtype: DType) -> Port {
    let ty = TensorType::new(axes, dtype);
    Port { role, ty }
}

/// One pick over kept keys, as served.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spec {
    pub seqs: usize,
    pub rows: usize,
    pub width: usize,
    pub keep: usize,
    pub layout: &'static dyn Layout,
    pub key: &'static dyn Stored,
    pub float: &'static dyn Stored,
}

impl Spec {
    /// Picks that attention reads, or that leave best first.
    pub fn graph(&self, attended: bool) -> Graph {
        self.graph_of(attended, false)
    }

    /// As `graph`. A `whole` read lets index keys leave.
    fn graph_of(&self, attended: bool, whole: bool) -> Graph {
        let m = Model::new(vec![
            Dim::bounded(Seqs, self.seqs as u64),
            Dim::bounded(Rows, self.rows.max(self.width) as u64),
            Dim::bounded(Context, self.width as u64),
            Dim::fixed(Heads, HEADS as u64),
            Dim::fixed(HeadDim, DIM as u64),
            Dim::fixed(Hidden, 1),
            Dim::fixed(Picks, self.keep as u64),
        ]);
        let ports = [
            port(Role::Tokens, [Rows, Heads, HeadDim], DType::F32),
            port(Role::Tokens, [Rows, HeadDim], DType::F32),
            port(Role::Tokens, [Rows, Hidden, Heads], DType::F32),
            port(Role::Slots, [Rows], DType::U32),
            port(Role::Positions, [Rows], DType::U32),
        ];
        let [q, k, w, slots, positions] = m.entry(EntryKind::Step, ports);
        // Computed values take the pinned form, inputs do not.
        let (q, w) = match attended {
            true => (q.scale(GIVEN), w.scale(GIVEN)),
            false => (q, w),
        };
        let by = [&slots, &positions];
        let kept = m.kept(TensorType::new([Seqs, Context, HeadDim], DType::F32));
        let k = k.append(&kept, by).gather(&slots);
        let hits = q.matmul_rows(&k).act(Act::Relu);
        let scores = hits.permute(&[0, 2, 1]).matmul_rows(&w);
        let seen = scores.reshape([Rows, Context]).causal(&positions);
        let picks = seen.top_k(Picks);
        if !attended {
            return m.finish([(Role::Keys, &picks)]);
        }
        let kept = m.kept(TensorType::new([Seqs, Context, Heads, HeadDim], DType::F32));
        let kv = q.append(&kept, by);
        let out = m.attend_rows(Mask::Causal, 0.125, [&q, &kv, &kv], by, Some(&picks));
        if !whole {
            return m.finish([(Role::Logits, &out)]);
        }
        // Beside a cache that lists alone read, index keys stay.
        let all = m.attend_rows(Mask::Causal, 0.125, [&q, &kv, &kv], by, None);
        m.finish([(Role::Logits, &out), (Role::Taps, &all)])
    }

    fn pins(&self) -> Pins {
        Pins {
            kept: self.key,
            activations: self.float,
            ..Pins::all(self.float)
        }
    }

    /// The host, with the same pins and layout.
    pub fn host(&self) -> Device {
        let mut dev = Device::default().pinned(self.pins());
        dev.kept = self.layout;
        dev
    }

    pub fn device(&self, arch: &str, knobs: &str) -> Device {
        let mut plat = Platform::preset("intel", "0xe223").expect("0xe223 preset");
        plat.arch = arch.into();
        let mut dev = Device::default().on(plat).pinned(self.pins());
        dev.kept = self.layout;
        for knob in knobs.split_whitespace() {
            dev.knobs.parse(&format!("dsa_pick:{knob}")).unwrap();
        }
        dev
    }

    pub fn plan_on(&self, dev: &Device) -> Plan {
        self.lowered(&self.graph(true), dev)
    }

    /// The plan whose index keys may leave the card.
    pub fn hosted(&self) -> Plan {
        self.lowered(&self.graph_of(true, true), &self.device("0xe223", ""))
    }

    fn lowered(&self, g: &Graph, dev: &Device) -> Plan {
        let sizes = [(Seqs, self.seqs), (Rows, self.rows), (Context, self.width)];
        let sizes = sizes.map(|(d, n)| (d, n as u64));
        // The key count is read at launch, as when serving.
        lower_upto(g, 0, Wants::ALL, &sizes, &[Context], dev).unwrap()
    }

    pub fn plan(&self, knobs: &str) -> Plan {
        self.plan_on(&self.device("0xe223", knobs))
    }
}

/// The fused pick's step, if the plan has one.
pub(crate) fn pick_step(plan: &Plan) -> Option<&Step> {
    plan.steps.iter().find(|s| s.kernel.name() == "dsa_pick")
}

/// The kernel text a step gives the card's compiler.
pub(crate) fn text_of(step: &Step) -> &'static str {
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("{} has generated text", step.kernel.name());
    };
    text[Backend::Intel]
}

/// OpenCL text as C: static group memory and braced vectors.
fn adapt(src: &str) -> String {
    let lines = src.lines().map(|l| {
        let t = l.trim();
        let array = t.starts_with("local ") && t.ends_with("];");
        if array {
            l.replacen("local ", "static ", 1)
        } else {
            l.into()
        }
    });
    let text = lines.collect::<Vec<_>>().join("\n");
    let vectors = ["short8", "uint8", "uint4", "uint2", "float4", "int2"];
    tessera_testkit::brace_vectors(&text, &vectors)
}

fn number(arg: &Arg, live: usize) -> usize {
    match arg {
        Arg::Value(b) => u32::from_le_bytes(b[..].try_into().unwrap()) as usize,
        Arg::Size(_) => live,
        other => panic!("not a number: {other:?}"),
    }
}

/// Whether clang is here, which a `Host` needs.
pub fn has_clang() -> bool {
    Command::new("clang").arg("--version").output().is_ok()
}

/// A kernel text built for the CPU.
pub(crate) struct Host(Scratch);

impl Host {
    /// Builds `step`'s text with clang.
    pub fn new(tag: &str, step: &Step, edit: Option<[&str; 2]>) -> Self {
        Self::edited(tag, step, edit.as_slice())
    }

    /// As `new`, with several parts of the text replaced.
    pub fn edited(tag: &str, step: &Step, edits: &[[&str; 2]]) -> Self {
        let mut text = text_of(step).to_string();
        for [from, to] in edits {
            assert_eq!(text.matches(from).count(), 1, "{from}");
            text = text.replace(from, to);
        }
        let dir = Scratch::new(&format!("dsa-{tag}"));
        std::fs::write(dir.join("dsa.kernel"), adapt(&text)).unwrap();
        let head = tessera_testkit::FIBER_C_HEAD;
        let main = format!("#define _GNU_SOURCE\n{head}{}", host::HOST_C);
        std::fs::write(dir.join("main.c"), main).unwrap();
        let flags = [
            "-O2",
            "-ffp-contract=off",
            "-Wno-unknown-pragmas",
            "-Wno-psabi",
            "-Wno-pass-failed",
        ];
        let mut build = Command::new("clang");
        build
            .current_dir(&*dir)
            .args(flags)
            .args(["main.c", "-lm", "-o", "run"]);
        let out = build.output().expect("clang");
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "clang failed:\n{log}");
        Self(dir)
    }

    /// Runs the launches. Gives the picks and the last table.
    pub fn run(
        &self,
        launches: &[Launch],
        live: usize,
        reads: &[Vec<u8>; 7],
        writes: [usize; 2],
    ) -> Result<[Vec<u32>; 2], String> {
        let [picks, table, _] = self.counted(launches, live, reads, writes)?;
        Ok([picks, table])
    }

    /// Picks from a given table, and each row's looks below.
    pub fn pick(
        &self,
        step: &Step,
        live: usize,
        positions: &[u32],
        table: &[u32],
    ) -> Result<[Vec<u32>; 2], String> {
        let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let mut launches = step.launches();
        launches.retain(|l| l.args.last().is_some_and(|a| number(a, live) == 1));
        assert_eq!(launches.len(), 1, "one slice of rows");
        let mut reads: [Vec<u8>; 7] = Default::default();
        reads[4] = words(positions);
        let given = self.0.join("table.bin");
        std::fs::write(&given, words(table)).unwrap();
        let writes = [step.write.bytes(), size_of_val(table)];
        let ran = self.counted(&launches, live, &reads, writes);
        std::fs::remove_file(&given).unwrap();
        let [picks, _, looks] = ran?;
        Ok([picks, looks])
    }

    /// As `run`, and how often each group looked below.
    fn counted(
        &self,
        launches: &[Launch],
        live: usize,
        reads: &[Vec<u8>; 7],
        writes: [usize; 2],
    ) -> Result<[Vec<u32>; 3], String> {
        let sizes = reads.iter().map(Vec::len).chain(writes);
        let mut lines: Vec<String> = sizes.map(|n| n.to_string()).collect();
        for l in launches {
            let Shape::Grid {
                across,
                down,
                threads,
            } = l.shape
            else {
                panic!("not a grid");
            };
            let numbers = l.args[9..].iter().map(|a| number(a, live));
            let words = [across * down, threads].into_iter().chain(numbers);
            lines.push(words.map(|n| n.to_string()).collect::<Vec<_>>().join(" "));
        }
        std::fs::write(self.0.join("run.txt"), lines.join("\n")).unwrap();
        for (i, bytes) in reads.iter().enumerate() {
            std::fs::write(self.0.join(format!("b{i}.bin")), bytes).unwrap();
        }
        let mut run = Command::new(self.0.join("run"));
        let out = run.current_dir(&*self.0).output().unwrap();
        if !out.status.success() {
            let log = String::from_utf8_lossy(&out.stderr);
            return Err(format!("{}: {log}", out.status));
        }
        let words = |bytes: &[u8]| -> Vec<u32> {
            let words = bytes.as_chunks::<4>().0.iter();
            words.map(|c| u32::from_le_bytes(*c)).collect()
        };
        let [picks, table] = ["b7.bin", "b8.bin"].map(|b| std::fs::read(self.0.join(b)).unwrap());
        Ok([&picks, &table, &out.stdout].map(|b| words(b)))
    }
}
