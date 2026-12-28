//! Register-resident Xe2 SIMD16 multi-Householder delta decode rule.

use std::fmt::Write as _;

use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Keeping, Kernel, Launch, Shape, Step, T, Tree, sites,
};

use crate::common::{
    COMMON_KERNEL, FADE_KERNEL, QkNorm, accepts_hh_io, check_hh_site, emits_hh_io, hh_on, hh_tune,
};
use crate::{INTEL_LACKS, Leaked, group_needs, intel, leak_cached};

const KERNEL: &str = include_str!("hh_decode.kernel");
const THREADS: usize = 64;
const TILE_V: usize = 16;
const MAX_GRID_X: usize = (1 << 31) - 1;

/// Entry point name for `key_width == 128`.
pub(crate) const ENTRY_128: &str = "intel_delta_hh_dec128";

/// Entry point name for `key_width == 64`.
pub(crate) const ENTRY_64: &str = "intel_delta_hh_dec64";

/// Compile-time specialization key for `hh_decode.kernel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HhDecKey {
    pub(crate) dk128: bool,
    pub(crate) tier: u8,
    pub(crate) commit: bool,
    pub(crate) keep_write: bool,
    pub(crate) io_flags: u8,
    pub(crate) q_norm: bool,
    pub(crate) k_norm: bool,
    pub(crate) qk_bf: u8,
    pub(crate) householder: u8,
    pub(crate) seqs: u32,
    pub(crate) heads: u32,
    pub(crate) kv_heads: u32,
    pub(crate) width: u32,
    pub(crate) scale_bits: u32,
    pub(crate) q_eps_bits: u32,
    pub(crate) q_scale_bits: u32,
    pub(crate) k_eps_bits: u32,
    pub(crate) k_scale_bits: u32,
}

impl HhDecKey {
    /// Exact SLM footprint matching `hh_decode.kernel` for this key.
    pub(crate) fn slm_bytes(self) -> usize {
        hh_dec_slm_bytes(
            self.dk128,
            self.tier,
            self.commit,
            self.householder as usize,
        )
    }
}

static SRC_CACHE: Leaked<HhDecKey, str> = Leaked::new();

/// Maximum rows cooperatively preloaded per SLM batch.
pub(crate) fn hh_batch_cap(householder: usize) -> usize {
    if householder <= 4 {
        4
    } else if householder <= 8 {
        2
    } else {
        1
    }
}

/// Selects row-count specialization tier for `hh_decode.kernel`.
pub(crate) fn hh_dec_tier(site: &sites::Delta, keeping: Keeping) -> u8 {
    let eff = keeping.rows(site.rows);
    if !eff.runtime() && eff.most() == 1 && keeping != Keeping::Commits {
        0
    } else if eff.most() <= hh_batch_cap(site.householder) {
        1
    } else if eff.most() <= 64 {
        2
    } else {
        3
    }
}

/// Exact SLM footprint in bytes matching `hh_decode.kernel`.
pub(crate) fn hh_dec_slm_bytes(dk128: bool, tier: u8, commit: bool, householder: usize) -> usize {
    if tier == 0 && !commit {
        return 0;
    }
    let dk = if dk128 { 128 } else { 64 };
    let batch = hh_batch_cap(householder);
    let kq_slots = if commit { householder } else { householder + 1 };
    let kq_words = batch * kq_slots * dk;
    let words = 128 + kq_words + batch * (householder * 16 + 1 + householder);
    (words * 4).next_multiple_of(32)
}

/// Packs 4-bit Q/K intermediate BF16 rounding mask.
pub(crate) fn pack_qk_bf(qk_bf: [bool; 4]) -> u8 {
    u8::from(qk_bf[0])
        | (u8::from(qk_bf[1]) << 1)
        | (u8::from(qk_bf[2]) << 2)
        | (u8::from(qk_bf[3]) << 3)
}

/// Builds cached specialized OpenCL source for `key`.
pub(crate) fn hh_dec_source(key: HhDecKey) -> &'static str {
    leak_cached(&SRC_CACHE, key, || {
        let texts = COMMON_KERNEL.len() + FADE_KERNEL.len() + KERNEL.len();
        let mut s = String::with_capacity(texts + 768);
        let b = |v: bool| u8::from(v);
        let io = |bit: u8| (key.io_flags >> bit) & 1;
        let qk = |bit: u8| (key.qk_bf >> bit) & 1;
        let _ = writeln!(s, "#define HH_DK128 {}", b(key.dk128));
        let _ = writeln!(s, "#define HH_TIER {}", key.tier);
        let _ = writeln!(s, "#define HH_COMMIT {}", b(key.commit));
        let _ = writeln!(s, "#define HH_KEEP_WRITE {}", b(key.keep_write));
        let _ = writeln!(s, "#define HH_Q_BF {}", io(0));
        let _ = writeln!(s, "#define HH_K_BF {}", io(1));
        let _ = writeln!(s, "#define HH_V_BF {}", io(2));
        let _ = writeln!(s, "#define HH_D_BF {}", io(3));
        let _ = writeln!(s, "#define HH_R_BF {}", io(4));
        let _ = writeln!(s, "#define HH_O_BF {}", io(5));
        let _ = writeln!(s, "#define HH_Q_NORM {}", b(key.q_norm));
        let _ = writeln!(s, "#define HH_K_NORM {}", b(key.k_norm));
        let _ = writeln!(s, "#define HH_HH {}u", key.householder);
        let _ = writeln!(s, "#define HH_Q_RMS_BF {}", qk(0));
        let _ = writeln!(s, "#define HH_Q_SC_BF {}", qk(1));
        let _ = writeln!(s, "#define HH_K_RMS_BF {}", qk(2));
        let _ = writeln!(s, "#define HH_K_SC_BF {}", qk(3));
        let _ = writeln!(s, "#define HH_SEQS {}u", key.seqs);
        let _ = writeln!(s, "#define HH_HEADS {}u", key.heads);
        let _ = writeln!(s, "#define HH_KV_HEADS {}u", key.kv_heads);
        let _ = writeln!(s, "#define HH_WIDTH {}u", key.width);
        let _ = writeln!(s, "#define HH_SCALE_BITS 0x{:08x}u", key.scale_bits);
        let _ = writeln!(s, "#define HH_Q_EPS_BITS 0x{:08x}u", key.q_eps_bits);
        let _ = writeln!(s, "#define HH_Q_SCALE_BITS 0x{:08x}u", key.q_scale_bits);
        let _ = writeln!(s, "#define HH_K_EPS_BITS 0x{:08x}u", key.k_eps_bits);
        let _ = writeln!(s, "#define HH_K_SCALE_BITS 0x{:08x}u", key.k_scale_bits);
        s.push_str(COMMON_KERNEL);
        s.push('\n');
        s.push_str(FADE_KERNEL);
        s.push('\n');
        s.push_str(KERNEL);
        s
    })
}

/// Register-resident SIMD16 Xe2 multi-HH delta recurrence kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "intel_delta_hh_decode",
    sizes = vec![self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS * 0.25,
    needs = group_needs(self.slm_bytes(), THREADS),
    source = intel((hh_dec_source(self.key()), self.entry())),
    launches = hh_dec_launches,
    accepts = hh_dec_accepts,
    emits = hh_dec_emits,
    commit = self.keeping.twin(|keeping| IntelDeltaHhDec { keeping, ..*self }),
    no_spare,
)]
struct IntelDeltaHhDec {
    site: sites::Delta,
    io_flags: u8,
    qk_norm: QkNorm,
    keeping: Keeping,
}

impl IntelDeltaHhDec {
    fn entry(&self) -> &'static str {
        if self.site.key_width == 128 {
            ENTRY_128
        } else {
            ENTRY_64
        }
    }

    fn key(&self) -> HhDecKey {
        let commit = self.keeping == Keeping::Commits;
        let tier = hh_dec_tier(&self.site, self.keeping);
        let q_norm = self.qk_norm.q_norm && !commit;
        let k_norm = self.qk_norm.k_norm;
        let one = 1.0f32.to_bits();
        let qk_bf = pack_qk_bf([
            q_norm && self.qk_norm.q_rms_bf,
            q_norm && self.qk_norm.q_sc_bf,
            k_norm && self.qk_norm.k_rms_bf,
            k_norm && self.qk_norm.k_sc_bf,
        ]);
        HhDecKey {
            dk128: self.site.key_width == 128,
            tier,
            commit,
            keep_write: self.keeping != Keeping::Peeks,
            io_flags: if commit {
                self.io_flags & 0b01_1110
            } else {
                self.io_flags
            },
            q_norm,
            k_norm,
            qk_bf,
            householder: self.site.householder as u8,
            seqs: self.site.seqs as u32,
            heads: self.site.heads as u32,
            kv_heads: self.site.kv_heads as u32,
            width: self.site.width as u32,
            scale_bits: if commit { 0 } else { self.site.scale.to_bits() },
            q_eps_bits: if q_norm {
                self.qk_norm.q_eps.to_bits()
            } else {
                0
            },
            q_scale_bits: if q_norm {
                self.qk_norm.q_scale.to_bits()
            } else {
                one
            },
            k_eps_bits: if k_norm {
                self.qk_norm.k_eps.to_bits()
            } else {
                0
            },
            k_scale_bits: if k_norm {
                self.qk_norm.k_scale.to_bits()
            } else {
                one
            },
        }
    }

    fn slm_bytes(&self) -> usize {
        self.key().slm_bytes()
    }
}

fn hh_dec_accepts(k: &IntelDeltaHhDec, input: usize, form: &dyn Stored) -> bool {
    accepts_hh_io(k.io_flags, input, form)
}

fn hh_dec_emits(k: &IntelDeltaHhDec, form: &dyn Stored) -> bool {
    emits_hh_io(k.io_flags, form)
}

fn hh_dec_launches(k: &IntelDeltaHhDec, step: &Step) -> Vec<Launch> {
    let tiles = k.site.width.div_ceil(TILE_V);
    let blocks = k.site.seqs * k.site.heads * tiles;
    let rows = Arg::size(k.keeping.rows(k.site.rows));
    let args = if k.keeping == Keeping::Commits {
        vec![
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.read(6),
            step.read(7),
            rows,
        ]
    } else {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.read(6),
            step.read(7),
            step.out(),
            rows,
        ]
    };
    vec![Launch {
        args,
        shape: Shape::grid((blocks, 1), THREADS),
    }]
}

/// Guards workgroup grid and scalar kernel argument bounds.
fn dec_bounds_ok(site: &sites::Delta) -> bool {
    let tiles = site.width.div_ceil(TILE_V);
    let Some(blocks) = site
        .seqs
        .checked_mul(site.heads)
        .and_then(|sh| sh.checked_mul(tiles))
    else {
        return false;
    };
    let Some(threads) = blocks.checked_mul(THREADS) else {
        return false;
    };
    blocks > 0
        && blocks <= MAX_GRID_X
        && u32::try_from(blocks).is_ok()
        && u32::try_from(threads).is_ok()
        && u32::try_from(site.seqs).is_ok()
        && u32::try_from(site.heads).is_ok()
        && u32::try_from(site.kv_heads).is_ok()
        && u32::try_from(site.width).is_ok()
        && u32::try_from(site.rows.most()).is_ok()
}

fn propose_hh_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let hh = check_hh_site(tree, at)?;
    let rows = hh.site.rows.most();
    if hh.site.seqs == 0 || !hh_on(tree, rows) {
        return None;
    }
    let tune = hh_tune(tree, rows);
    let exact = tree.compute_at(at) == Compute::Exact;
    if let Some(drafts) = crate::hh_four::propose_run(&hh, &tune, exact) {
        return Some(drafts);
    }
    if rows == 0 || rows > tune.dec_max_rows() || !dec_bounds_ok(&hh.site) {
        return None;
    }
    let kernel = IntelDeltaHhDec {
        site: hh.site,
        io_flags: hh.io_flags,
        qk_norm: hh.qk_norm,
        keeping: hh.keeping,
    };
    Some(vec![Draft::new(kernel, hh.reads, hh.site.out())])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_delta_hh_decode", propose_hh_decode);
