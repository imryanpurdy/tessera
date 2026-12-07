//! Teacher-forced logits and layer taps of a Flash-Next checkpoint cut to its first layers, on the
//! backend TESSERA_BACKEND picks. Two runs (host, intel) of the same build give the device gate.
//! GATE_EXACT_ROWS pins prefill to exactly N rows so rows = 5, 16, 32, 64 and the forced decode steps
//! land on exact shapes. Mirrors glm53f_gate on the Qwen3.8-Flash-Next cut (3 GDN + 1 full attn).
//! Usage: flashnext_gate <model dir> <manifest> <layers> <out dir> <prompt text> [kv dtype]

use std::io::Write;
use tessera_bundle::{Overrides, load_tapped};
use tessera_engine::hf::LAYERS;
use tessera_engine::{Engine, Recipe, Row, Steps};
use tessera_rules as _;

fn floats(path: &std::path::Path, data: &[f32]) {
    let mut f = std::fs::File::create(path).expect("create");
    for x in data {
        f.write_all(&x.to_le_bytes()).expect("write");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&args[1]);
    let manifest = args[2].as_str();
    let layers: u64 = args[3].parse().expect("layers");
    let out = std::path::Path::new(&args[4]);
    let prompt = args[5].as_str();
    let kv = args.get(6).map(String::as_str);
    std::fs::create_dir_all(out).expect("out dir");
    let settings = tessera_frontend_settings::read();
    let lanes = settings.host_lanes;
    let mut overrides = Overrides::default();
    let text: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).expect("config"))
            .expect("config json");
    let mut cut = text["text_config"].clone();
    cut[LAYERS.name] = layers.into();
    for list in ["layer_types", "mlp_layer_types"] {
        if let Some(v) = cut[list].as_array_mut() {
            v.truncate(layers as usize);
        }
    }
    overrides.set("config.json", "text_config", cut);
    let taps: Vec<u64> = (1..=layers).collect();
    let t0 = std::time::Instant::now();
    let loaded = load_tapped(dir, [1, 4096], &[], Steps::Plain, &overrides, Some(manifest), &taps)
        .expect("load");
    let mut pins = loaded.pins.clone().expect("checkpoint pins");
    if let Some(kv) = kv {
        pins = pins.kept(tessera_engine::form::named(kv).expect("kv form"));
    }
    if let Ok(act) = std::env::var("GATE_ACT") {
        pins = pins.activations(tessera_engine::form::named(&act).expect("activation form"));
    }
    if std::env::var("GATE_PINS").is_ok() {
        for w in &loaded.graph.weights {
            let path = tessera_graph::PathSeg::dotted(&w.path);
            if path.starts_with("moe.") && !path.contains("router") {
                let mixed = pins.mixed.get(&path).map(|v| v.len());
                let bytes = pins.mixed_bytes(&path, None, &w.ty.shape.0.iter().map(|_| 0).collect::<Vec<_>>());
                println!("{path} form={} mixed={mixed:?} shape={:?} {bytes:?}", pins.form(&w.path).name(), w.ty.shape);
            }
        }
        return;
    }
    let mut recipe = Recipe {
        pins,
        config: loaded.config.clone(),
        ..Recipe::default()
    };
    if std::env::var("GATE_COMPUTE").as_deref() == Ok("bf16") {
        recipe.compute = tessera_engine::Compute::Bf16;
    }
    if let Ok(barred) = std::env::var("GATE_BARRED") {
        recipe.barred = barred.split(',').map(str::to_string).collect();
    }
    // GATE_BARRED matched kernel names only; rule names need a scoped bar.
    if let Ok(rules) = std::env::var("GATE_BAR_RULES") {
        recipe.scoped.push(tessera_lower::Scoped {
            at: "*".into(),
            barred: rules.split(',').map(str::to_string).collect(),
            ..Default::default()
        });
    }
    if let Ok(shape) = std::env::var("GATE_SHAPE") {
        recipe.shape.parse(&shape).expect("GATE_SHAPE");
    }
    let decode: usize = std::env::var("GATE_DECODE").map_or(0, |n| n.parse().expect("GATE_DECODE"));
    let mut ids = loaded.tokenizer.encode(prompt).expect("tokenize");
    // GATE_EXACT_ROWS: the prompt must be long enough; the run then uses exactly N rows.
    if let Ok(n) = std::env::var("GATE_EXACT_ROWS") {
        let n: usize = n.parse().expect("GATE_EXACT_ROWS");
        assert!(ids.len() >= n, "GATE_EXACT_ROWS={n} but the prompt encodes to {} tokens", ids.len());
        ids.truncate(n);
    }
    let paths: Vec<String> = (loaded.graph.weights.iter())
        .map(|w| tessera_graph::PathSeg::dotted(&w.path))
        .collect();
    let mut engine = Engine::open(loaded.graph, 4096, &recipe, &settings).expect("open");
    // Flash-Next entry 0 reads untied token rows from the host Role::Ple store, like kfly_capture.
    if let Some(ple) = loaded.ple {
        engine.set_ple(tessera_engine::PleStore::open(ple).expect("ple store"));
    }
    if std::env::var("GATE_EXPLAIN").is_ok() {
        // Prints each node's offers and costed ways for decode and the gate's prefill shapes.
        let phases: Vec<(&str, u64, bool)> =
            vec![
                ("decode-1", 1, false),
                ("prefill-1", 1, true),
                ("prefill-5", 5, true),
                ("prefill-16", 16, true),
                ("prefill-32", 32, true),
                ("prefill-64", 64, true),
            ];
        for (phase, n, prefill) in phases {
            let report = if prefill { engine.prefill_report(n as usize) } else { engine.lowering_report(n as usize) };
            let report = report.expect("report");
            println!("EXPLAIN {phase} {}", report.format(usize::MAX));
            let mut offered: std::collections::BTreeMap<&str, usize> = Default::default();
            for rule in report.offered.iter().flat_map(|(_, rules)| rules) {
                *offered.entry(rule).or_default() += 1;
            }
            println!("EXPLAIN {phase} offered {offered:?}");
            for v in &report.variants {
                println!("EXPLAIN {phase} variant {} chosen {:?} ways {:?}", v.site, v.chosen, v.ways);
            }
        }
        return;
    }
    if let Ok(report) = engine.lowering_report(1)
        && let Some(text) = report.notice(true, "--explain-lowering")
    {
        eprintln!("{text}");
    }
    let trace = std::env::var("GATE_TRACE").is_ok();
    (loaded.weights)
        .each(|at, w| {
            if trace {
                let (form, bytes) = match w {
                    tessera_engine::Weight::Floats(t) => ("floats", 4 * t.shape.iter().product::<usize>()),
                    tessera_engine::Weight::Packed(f, b) => (f.name(), b.len()),
                    tessera_engine::Weight::Filed(f, file) => (f.name(), file.bytes()),
                };
                eprintln!("load {at} {} {form} {bytes}", paths[at as usize]);
            }
            engine.load_weight(at, w)
        })
        .expect("load weights");
    engine.ready().expect("ready");
    let loaded_s = t0.elapsed().as_secs_f64();
    let rows: Vec<Row> = (ids.iter().enumerate())
        .map(|(p, t)| Row {
            slot: 0,
            token: *t,
            position: p as u32,
        })
        .collect();
    let t1 = std::time::Instant::now();
    let (logits, tapped) = engine.step_logits(&rows).expect("step");
    let step_s = t1.elapsed().as_secs_f64();
    let vocab = logits.len() / rows.len();
    let last = &logits[(rows.len() - 1) * vocab..];
    let mut next = (0..vocab).max_by(|a, b| last[*a].total_cmp(&last[*b])).expect("vocab") as u32;
    let width = tapped.len() / rows.len();
    std::fs::write(
        out.join("tokens.txt"),
        ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
    )
    .expect("tokens");
    floats(&out.join("logits.f32"), &logits);
    floats(&out.join("taps.f32"), &tapped);
    let device = format!("{:?}", engine.device());
    let forced: Vec<u32> = std::env::var("GATE_FORCE").map_or(Vec::new(), |v| v.split(',').map(|t| t.parse().expect("GATE_FORCE")).collect());
    let meta = |decode: usize, decode_ms: f64, made: &[u32]| {
        format!(
            "{{\"decode\":{decode},\"decode_ms\":{decode_ms:.3},\"made\":{made:?},\"forced\":{forced:?},\"layers\":{layers},\"rows\":{},\"vocab\":{vocab},\"tap_width\":{width},\"taps\":{},\"device\":{:?},\"lanes\":{lanes},\"loaded_s\":{loaded_s:.2},\"step_s\":{step_s:.3}}}\n",
            rows.len(),
            taps.len(),
            device,
        )
    };
    std::fs::write(out.join("meta.json"), meta(0, 0.0, &[])).expect("meta");
    let mut made = Vec::with_capacity(decode);
    let t2 = std::time::Instant::now();
    // GATE_FORCE: decode these tokens one row at a time, keeping logits and taps per step.
    let (mut dec_logits, mut dec_taps) = (Vec::new(), Vec::new());
    for (i, token) in forced.iter().enumerate() {
        let row = Row {
            slot: 0,
            token: *token,
            position: (ids.len() + i) as u32,
        };
        let (l, t) = engine.step_logits(&[row]).expect("forced decode");
        made.push((0..vocab).max_by(|a, b| l[*a].total_cmp(&l[*b])).expect("vocab") as u32);
        dec_logits.extend(l);
        dec_taps.extend(t);
    }
    for i in 0..if forced.is_empty() { decode } else { 0 } {
        let row = Row {
            slot: 0,
            token: next,
            position: (ids.len() + i) as u32,
        };
        next = engine.step(&[row]).expect("decode")[0];
        made.push(next);
    }
    if !forced.is_empty() {
        floats(&out.join("logits_dec.f32"), &dec_logits);
        floats(&out.join("taps_dec.f32"), &dec_taps);
    }
    let decode_ms = t2.elapsed().as_secs_f64() * 1e3 / decode.max(1).max(forced.len()) as f64;
    let meta = meta(decode, decode_ms, &made);
    std::fs::write(out.join("meta.json"), &meta).expect("meta");
    print!("{meta}");
}
