//! Plan, compile and device checks of bf16 conv.

use std::process::Command;

use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{Act, Graph};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Weight};
use tessera_lower::{Backend, Plan, Recipe, Settings, Shape, Source, View, lower};
use tessera_run_device::{Run, open};
use tessera_testkit::{Noise, Scratch};

use super::{Device, Pins, b70, conv_between, conv_graph, picks};
use crate::conv::{BF16_KILL, bf16_text};

/// Slots, and the width of the served values.
const SEQS: u64 = 16;
const WIDTH: u64 = 1536;

/// `dev` with bf16 activations and the knobs in `spec`.
fn bf16_on(dev: Device, spec: &str) -> Device {
    let mut shape = tessera_lower::Knobs::default();
    if !spec.is_empty() {
        shape.parse(spec).unwrap();
    }
    dev.with(&Recipe {
        pins: Pins::all(BF16_FORM).activations(BF16_FORM),
        shape,
        ..Recipe::default()
    })
}

/// Kernel names, entries and launches, for comparing whole plans.
fn steps(plan: &Plan) -> Vec<String> {
    let step = |s: &tessera_lower::Step| {
        let shapes: Vec<_> = s
            .launches()
            .iter()
            .map(|l| format!("{:?}", l.shape))
            .collect();
        format!("{} {} {shapes:?}", s.kernel.name(), s.kernel.entry())
    };
    plan.steps.iter().map(step).collect()
}

fn has(plan: &Plan, name: &str) -> bool {
    plan.steps.iter().any(|s| s.kernel.name().starts_with(name))
}

/// A conv with a SiLU after an activation stage.
fn graph(width: u64, dilation: u64) -> Graph {
    let dims = [SEQS, width, 4, dilation, 2048];
    conv_between(dims, |t| t.scale(1.0), |t| t.act(Act::Silu))
}

fn all_bf16(dev: Device) -> Device {
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
    dev.pinned(pins.outputs(BF16_FORM))
}

fn plan(dev: &Device, dilation: u64, rows: u64) -> Plan {
    let g = graph(WIDTH, dilation);
    lower(&g, 0, &[(Seqs, SEQS), (Rows, rows)], dev).unwrap()
}

/// The bf16 site is native on this chip only.
pub fn check_conv_bf16_plan() {
    let on = all_bf16(bf16_on(Device::default().on(b70()), ""));
    let off = all_bf16(bf16_on(Device::default().on(b70()), "intel_conv1d:bf16=0"));
    let mut other = b70();
    other.arch = "0xe20b".into();
    let other = all_bf16(bf16_on(Device::default().on(other), ""));
    for (dilation, entry) in [(1u64, "intel_conv_t4_d1"), (3, "intel_conv_t4_d3")] {
        for rows in [1u64, 4, 16, 17, 2048] {
            let got = plan(&on, dilation, rows);
            let names = steps(&got);
            // The stage before, then the conv with its SiLU.
            assert_eq!(names.len(), 2, "{names:?}");
            let step = &got.steps[1];
            assert_eq!(*step.kernel.entry(), *entry, "{names:?}");
            match step.kernel.source() {
                Source::Fixed { text, .. } => assert_eq!(text[Backend::Intel], bf16_text()),
                Source::Made(_) => panic!("{entry} has fixed text"),
            }
            if rows <= 16 {
                let Shape::Grid { down, .. } = step.launches()[0].shape else {
                    panic!("{entry} runs a grid");
                };
                assert_eq!(down as u64, rows.min(SEQS), "rows {rows}");
            }
            // Knob, kill switch and other chips stay portable.
            let want = plan(&off, dilation, rows);
            assert!(!has(&want, "intel_conv") && want.steps.len() > 3);
            // SAFETY: nextest isolates each test in its own process.
            unsafe { std::env::set_var(BF16_KILL, "1") };
            assert_eq!(steps(&plan(&on, dilation, rows)), steps(&want), "killed");
            // SAFETY: nextest isolates each test in its own process.
            unsafe { std::env::remove_var(BF16_KILL) };
            assert_eq!(steps(&plan(&other, dilation, rows)), steps(&want));
        }
        // f32 sites keep the f32 entries.
        assert_eq!(
            picks(&conv_graph(SEQS, WIDTH, 4, dilation, 2048), 4),
            [entry]
        );
    }
}

/// Spill, private and SLM bytes under the runtime's options.
fn spills(tag: &str, text: &str, entries: &[&str]) -> Vec<[u32; 3]> {
    let dir = Scratch::new(tag);
    let (cl, out) = (dir.join("k.cl"), dir.join("out"));
    std::fs::write(&cl, text).unwrap();
    let run = Command::new("ocloc")
        .args(["compile", "-device", "0xe223", "-options", "", "-file"])
        .arg(&cl)
        .arg("-out_dir")
        .arg(&out)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&run.stdout).to_string();
    assert!(
        run.status.success(),
        "{log}{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let files = std::fs::read_dir(&out).unwrap().flatten().map(|e| e.path());
    let bin = files
        .into_iter()
        .find(|p| p.extension().is_some_and(|x| x == "bin"));
    let info = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(bin.expect("a device binary"))
        .output()
        .unwrap();
    let info = String::from_utf8_lossy(&info.stdout).replace("\\n", "\n");
    let sizes = |entry: &&str| {
        let at = info
            .lines()
            .map(str::trim)
            .skip_while(|l| l.strip_prefix("- name:").is_none_or(|n| n.trim() != *entry));
        let mine: Vec<&str> = at
            .skip(1)
            .take_while(|l| !l.starts_with("- name:"))
            .collect();
        assert!(mine.contains(&"simd_size:       16"), "{entry}: {mine:?}");
        ["spill_size", "private_size", "slm_size"].map(|key| {
            let line = mine
                .iter()
                .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'));
            line.map_or(0, |v| v.trim().parse().unwrap())
        })
    };
    entries.iter().map(sizes).collect()
}

/// The bf16 entries fit the registers.
pub fn check_conv_bf16_spills() {
    if Command::new("ocloc").arg("--version").output().is_err() {
        eprintln!("ocloc unavailable, skipping spill sizes");
        return;
    }
    let entries = ["intel_conv_t4_d1", "intel_conv_t4_d3"];
    let got = spills("conv-bf16", bf16_text(), &entries);
    for (entry, [spill, private, slm]) in entries.iter().zip(got) {
        println!("{entry}: spill {spill} private {private} slm {slm}");
        assert_eq!(spill, 0, "{entry}");
    }
}

/// On a card: bf16 bits equal the rounded f32 entry's.
pub fn check_conv_bf16_device(dev: &Device, settings: &Settings) {
    // f32 values round to bf16, bf16 values stay.
    let round = |t: &Tensor| match t.floats() {
        Ok(v) => BF16_FORM.roundtrip(v),
        Err(_) => {
            let words = t.bytes().as_chunks::<2>().0.iter();
            let wide = |b: &[u8; 2]| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
            words.map(wide).collect()
        }
    };
    let full = |form: &'static dyn Load| Pins::all(BF16_FORM).activations(form).outputs(form);
    let devs = [BF16_FORM as &'static dyn Load, F32_FORM].map(|f| dev.clone().pinned(full(f)));
    let mut draws = Noise(53);
    let width = 512usize;
    let mut seen = 0;
    for dilation in [1u64, 3] {
        let g = graph(width as u64, dilation);
        let taps: Vec<f32> = (0..width * 4).map(|_| draws.draw() * 0.5).collect();
        let taps = Weight::Packed(BF16_FORM, BF16_FORM.pack(&taps));
        let mut runs: [Option<Box<dyn Run>>; 2] = [None, None];
        for (turn, rows) in [1u32, 4, 16, 1, 64, 16].into_iter().enumerate() {
            let n = rows as usize;
            let x: Vec<f32> = (0..n * width).map(|_| draws.draw() * 2.0).collect();
            let slots = (0..rows).map(|r| (r * 5 + 11) % 16).collect();
            let pos = (0..rows).map(|r| turn as u32 * 64 + r / 16).collect();
            let feeds = [
                Tensor::f32(vec![n, width], BF16_FORM.roundtrip(&x)),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], pos),
            ];
            let views: Vec<View> = feeds.iter().map(Tensor::view).collect();
            let mut outs = Vec::new();
            for (dev, run) in devs.iter().zip(&mut runs) {
                let plan = lower(&g, 0, &[(Seqs, SEQS), (Rows, rows.into())], dev).unwrap();
                let last = steps(&plan).pop().unwrap();
                assert!(last.starts_with("intel_conv"), "{:?}", steps(&plan));
                let run = match run {
                    Some(r) => {
                        r.replan(&plan).unwrap();
                        r
                    }
                    None => {
                        let mut r = open(plan, settings).unwrap();
                        r.load_weight(0, &taps).unwrap();
                        run.insert(r)
                    }
                };
                outs.push(round(&run.run(&views).unwrap().remove(0)));
            }
            assert!(outs[0].iter().any(|v| *v != 0.0));
            seen += outs[0].len();
            assert_eq!(
                outs[0], outs[1],
                "dilation {dilation} turn {turn} rows {rows}"
            );
        }
    }
    println!("conv bf16 device: {seen} outputs match bit for bit");
}
