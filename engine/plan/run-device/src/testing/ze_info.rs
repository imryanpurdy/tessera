//! Compiles OpenCL with `ocloc` and reads `.ze_info` kernel resources.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use tessera_codegen::Dialect;
use tessera_graph::{DimName, Graph};
use tessera_lower::{Device, Pins, Plan, Platform, Source, kept, lower};
use tessera_mem::Tensor;
use tessera_run::{Run, open};

use super::host;

/// Kernel resource numbers by kernel name.
type ZeInfo = BTreeMap<String, BTreeMap<String, u64>>;

/// An Intel device preset for compile gates.
pub fn intel(arch: &str) -> Device {
    let p = Platform::preset("intel", arch).unwrap_or_else(|| panic!("no {arch}"));
    Device::guess(&host()).on(p)
}

/// Lowers `g` on `dev` under `knobs` and kept `layout`.
fn plan_on(
    dev: Device,
    g: &Graph,
    sizes: &[(DimName, u64)],
    kernel: &str,
    layout: &str,
    knobs: &str,
) -> (String, Plan) {
    let mut dev = dev;
    dev.kept = kept::named(layout).unwrap_or_else(|| panic!("no {layout}"));
    if !knobs.is_empty() {
        dev.knobs.parse(knobs).expect("knobs");
    }
    let plan = lower(g, 0, sizes, &dev).expect("lower");
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == kernel)
        .unwrap_or_else(|| panic!("no {kernel} step"));
    (step.kernel.source().entry().to_owned(), plan)
}

/// Lowers `g` on `dev` and renders the `kernel` step's OpenCL.
pub fn opencl_on(
    dev: Device,
    g: &Graph,
    sizes: &[(DimName, u64)],
    kernel: &str,
    layout: &str,
    knobs: &str,
) -> (String, String) {
    let (entry, plan) = plan_on(dev, g, sizes, kernel, layout, knobs);
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == kernel)
        .unwrap_or_else(|| panic!("no {kernel} step"));
    let Source::Made(body) = step.kernel.source() else {
        panic!("{kernel} is not made");
    };
    (entry, body.text().render(Dialect::OpenCl))
}

/// Compiles `cl` for an Intel `device`, or `None` without `ocloc`.
fn compile(tag: &str, device: &str, cl: &str) -> Option<ZeInfo> {
    if Command::new("ocloc").arg("--version").output().is_err() {
        return None;
    }
    let pid = std::process::id();
    let out = Path::new("/tmp").join(format!("ze_info_{tag}_{pid}"));
    let src = out.with_extension("cl");
    std::fs::write(&src, cl).expect("write cl");
    let build = Command::new("ocloc")
        .args([
            "compile",
            "-file",
            src.to_str().expect("utf-8 path"),
            "-device",
            device,
            "-output",
            out.to_str().expect("utf-8 path"),
        ])
        .output()
        .expect("ocloc");
    let text = if build.status.success() {
        let bin = binary(&out)?;
        let dump = Command::new("readelf")
            .args(["-p", ".ze_info", bin.to_str().expect("utf-8 path")])
            .output()
            .expect("readelf");
        String::from_utf8_lossy(&dump.stdout).into_owned()
    } else {
        String::new()
    };
    let _ = std::fs::remove_dir_all(&out);
    let _ = std::fs::remove_file(&src);
    assert!(
        build.status.success(),
        "ocloc failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    Some(parse(&text))
}

/// The `.bin` file `ocloc` wrote beside `out`.
fn binary(out: &Path) -> Option<PathBuf> {
    std::fs::read_dir(out)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "bin"))
}

/// Splits `.ze_info` text into numbers by kernel name.
fn parse(text: &str) -> ZeInfo {
    let mut out: ZeInfo = ZeInfo::new();
    let mut cur = String::new();
    for line in text.lines() {
        let body = match line.find(']') {
            Some(i) => line[i + 1..].trim(),
            None => line.trim(),
        };
        let Some((k, v)) = body.split_once(':') else {
            continue;
        };
        let key = k.trim().trim_start_matches('-').trim();
        let val = v.trim().trim_end_matches("\\n").trim().trim_matches('\'');
        if key.eq_ignore_ascii_case("name") {
            cur = val.to_string();
            out.entry(cur.clone()).or_default();
            continue;
        }
        if let Ok(n) = val.parse::<u64>()
            && !cur.is_empty()
        {
            out.entry(cur.clone())
                .or_default()
                .insert(key.to_string(), n);
        }
    }
    out
}

/// The register file, spill and scratch a kernel needs.
fn cost(k: &BTreeMap<String, u64>) -> (u64, u64, u64) {
    let grf = k.get("grf_count").copied().unwrap_or(0);
    let spill = k
        .get("spill_size")
        .or_else(|| k.get("spill_mem_size"))
        .copied()
        .unwrap_or(0);
    let scratch = k.get("scratch_mem_size").copied().unwrap_or(0);
    (grf, spill, scratch)
}

/// Group memory one workgroup asks for.
fn slm(k: &BTreeMap<String, u64>) -> u64 {
    k.get("slm_size")
        .copied()
        .unwrap_or_else(|| panic!("no slm_size in {k:?}"))
}

/// Asserts a kernel fits register and group memory budgets.
fn within(k: &BTreeMap<String, u64>, grf: u64, bytes: u64) {
    let (g, spill, scratch) = cost(k);
    assert!(g <= grf, "grf={g}");
    assert_eq!(spill, 0, "spill={spill}");
    assert_eq!(scratch, 0, "scratch={scratch}");
    assert!(slm(k) <= bytes, "slm={}", slm(k));
}

/// Compiles `cl` and gates `entry` on its budgets.
pub fn gate(tag: &str, device: &str, cl: &str, entry: &str, grf: u64, bytes: u64) {
    let Some(info) = compile(tag, device, cl) else {
        return;
    };
    let k = info.get(entry).unwrap_or_else(|| panic!("missing {entry}"));
    eprintln!("{tag} ({entry}): {k:?}");
    within(k, grf, bytes);
}

/// Runs two `knobs` settings and asserts they agree exactly.
#[allow(clippy::too_many_arguments)]
pub fn agree_bits(
    g: &Graph,
    sizes: &[(DimName, u64)],
    favor: &str,
    kernel: &str,
    layout: &str,
    knobs: [(&str, bool); 2],
    pins: Pins,
    inputs: &[Tensor],
) {
    let mut held = None;
    for (knobs, sq) in knobs {
        let dev = Device::guess(&host()).favoring(favor).pinned(pins.clone());
        let (entry, plan) = plan_on(dev, g, sizes, kernel, layout, knobs);
        assert_eq!(entry.ends_with("_sq"), sq, "{knobs}: {entry}");
        let mut runner = None;
        let out = run_once(&mut runner, plan, inputs);
        let bits: Vec<u32> = out
            .floats()
            .expect("f32 output")
            .iter()
            .map(|f| f.to_bits())
            .collect();
        match &held {
            Some(want) => assert_eq!(want, &bits, "{knobs} disagrees"),
            None => held = Some(bits),
        }
    }
}

/// Runs `plan` once on the host over `inputs`.
fn run_once(runner: &mut Option<Box<dyn Run>>, plan: Plan, inputs: &[Tensor]) -> Tensor {
    let r = match runner.as_mut() {
        Some(r) => {
            r.replan(&plan).expect("replan");
            r
        }
        None => {
            let table = plan.table;
            let r = runner.insert(open(plan, &host()).expect("open"));
            if let Some(table) = table {
                let pages: Vec<u8> = (0..table.len as u32)
                    .rev()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                r.held_mut().upload(table, &pages).expect("upload");
            }
            r
        }
    };
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    r.run(&views).expect("run").remove(0)
}
