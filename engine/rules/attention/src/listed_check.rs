//! Intel Xe2 `.ze_info` zero-spill check for `listed_attend`.

use std::path::Path;
use std::process::Command;

use tessera_codegen::Dialect;
use tessera_codegen::form::INT4_512_FORM;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Extent, Kernel, Source, kept};

use crate::listed::{ListedAttend, Sizes};

fn ze_metric(text: &str, entry: &str, keys: &[&str]) -> u64 {
    let mut hit = false;
    for line in text.lines() {
        let s = line.split_once(']').map_or(line, |(_, r)| r).trim();
        if let Some((k, v)) = s.split_once(':') {
            let k = k.trim().trim_start_matches('-').trim();
            let v = v.trim().trim_end_matches("\\n").trim().trim_matches('\'');
            if k.eq_ignore_ascii_case("name") {
                hit = v == entry;
            } else if hit && keys.contains(&k) {
                return v.parse().unwrap_or(0);
            }
        }
    }
    0
}

fn sample_sizes(width: usize, int4_kv: bool) -> Sizes {
    let kv = if int4_kv { INT4_512_FORM } else { BF16_FORM };
    Sizes {
        len: 16 * width,
        seqs: 1,
        queries: 1,
        keys: Extent::Fixed(64),
        context: 64,
        kept: kept::named("paged").expect("paged layout"),
        heads: 16,
        kv_heads: 1,
        width,
        picks: 64,
        ragged: true,
        from_list: false,
        sink_mode: 0,
        rel_win: 0,
        scale: 1.0 / (width as f32).sqrt(),
        window: (64, 0),
        q_form: BF16_FORM,
        k_form: kv,
        v_form: kv,
        out_form: BF16_FORM,
    }
}

/// Checks Xe2 GRF count and zero spill.
pub fn assert_bmg_nospill() {
    if Command::new("ocloc").arg("--version").output().is_err() {
        return;
    }
    for (tag, width, int4_kv) in [
        ("w512i4", 512, true),
        ("w512bf", 512, false),
        ("w128bf", 128, false),
    ] {
        let kernel = ListedAttend(sample_sizes(width, int4_kv), 8, 1, 32);
        let Source::Made(body) = kernel.source() else {
            panic!("expected Source::Made for listed_attend");
        };
        let base = format!("/tmp/listed_{tag}_{}", std::process::id());
        let (src, bin, spv) = (
            format!("{base}.cl"),
            format!("{base}_bmg.bin"),
            format!("{base}_bmg.spv"),
        );
        std::fs::write(&src, body.text().render(Dialect::OpenCl)).unwrap();
        let build = Command::new("ocloc")
            .args(["compile", "-file", &src, "-device", "bmg", "-output", &base])
            .output()
            .unwrap();
        let dump = Command::new("readelf")
            .args(["-p", ".ze_info", &bin])
            .output()
            .unwrap();
        for f in [&src, &bin, &spv] {
            let _ = std::fs::remove_file(Path::new(f));
        }
        assert!(
            build.status.success(),
            "{tag}: {}",
            String::from_utf8_lossy(&build.stderr)
        );
        let txt = String::from_utf8_lossy(&dump.stdout);
        assert!(ze_metric(&txt, &body.entry, &["grf_count"]) <= 128, "{tag}");
        assert_eq!(
            ze_metric(
                &txt,
                &body.entry,
                &["spill_size", "spill_mem_size", "scratch_mem_size"]
            ),
            0,
            "{tag}"
        );
    }
}
