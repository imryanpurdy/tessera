//! Fused post-gate RMSNorm rule for Intel Xe2 GDP outputs.

use tessera_graph::Order;
use tessera_lower::sites::PostGateNorm;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Tree, load_key,
    plan_target,
};

use crate::common::{COMMON_KERNEL, fixed_args, gdp_fuse_allowed};
use crate::{INTEL_LACKS, Leaked, group_needs, intel, leak_cached};

/// Xe2 subgroup lane count used by `intel_norm_gate`.
pub(crate) const NG_SG_LANES: usize = 16;

/// Maximum X work-group count per 2D OpenCL launch.
pub(crate) const NG_MAX_GX: usize = 65_535;

/// Rule name registered for Intel Xe2 post-gate RMSNorm.
pub(crate) const NG_RULE: &str = "intel_norm_gate";

/// Single-subgroup entry name for general fallback batches.
pub(crate) const NG_ENTRY_W1: &str = "intel_norm_gate_w1";

/// Four-subgroup entry name for general fallback batches.
pub(crate) const NG_ENTRY_W4: &str = "intel_norm_gate_w4";

/// Raw OpenCL source body for `intel_norm_gate`.
pub(crate) const NG_KERNEL: &str = include_str!("norm_gate.kernel");

tessera_lower::knob_table! {
    kernel "intel_norm_gate" as NgTune;
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    small_limit = 256, knob 0..=4096;
    // 1 puts the spec's numbers into the text, 2 drops their arguments.
    fixed = 0, knob 0..=2;
    fixed = 1, chip "0xe223";
}

/// Cached OpenCL source behind the lines `fixed`.
pub(crate) fn ng_source_text(fixed: &str) -> &'static str {
    static TEXTS: Leaked<String, str> = Leaked::new();
    leak_cached(&TEXTS, fixed.to_owned(), || {
        format!("{fixed}{COMMON_KERNEL}\n{NG_KERNEL}")
    })
}

/// The numbers every launch of `spec` has, rows aside.
pub(crate) fn ng_fixed(spec: PostGateNorm) -> String {
    let values = [
        ("groups", spec.groups),
        ("width", spec.width),
        ("head_dim", spec.head_dim),
        ("flags", ng_flags(spec) as usize),
    ];
    fixed_args("NG_FIXED", &values)
}

/// Specialization key for fast width-64 no-skip `intel_norm_gate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct NgFastKey {
    pub(crate) groups: usize,
    pub(crate) eps_bits: u32,
    pub(crate) flags: u32,
    pub(crate) mode: u8,
}

/// Returns cached specialized `(source, entry)` for `key`.
pub(crate) fn ng_fast_source(key: NgFastKey) -> (&'static str, &'static str) {
    static SRC: Leaked<NgFastKey, str> = Leaked::new();
    static ENT: Leaked<NgFastKey, str> = Leaked::new();
    let tag = match key.mode {
        0 => "fw1",
        1 => "fw4g",
        _ => "fw4r",
    };
    let entry = leak_cached(&ENT, key, || {
        format!(
            "intel_norm_gate_{tag}_{}_{:02x}_{:08x}",
            key.groups, key.flags, key.eps_bits
        )
    });
    let text = leak_cached(&SRC, key, || {
        format!(
            "#define NG_FAST_MODE {}\n\
             #define NG_FAST_ENTRY {entry}\n\
             #define NG_GROUPS {}u\n\
             #define NG_FLAGS {:#04x}u\n\
             #define NG_EPS_BITS {:#010x}u\n\
             {COMMON_KERNEL}\n{NG_KERNEL}",
            key.mode, key.groups, key.flags, key.eps_bits
        )
    });
    (text, entry)
}

/// Selects specialized 32-byte-arg mode (`0=w1, 1=w4g, 2=w4r`).
pub(crate) fn ng_fast_mode(sp: PostGateNorm, sgs: usize) -> Option<u8> {
    if sp.width != 64 || sp.has_d || sp.groups == 0 || sp.rows == 0 || sp.groups > NG_MAX_GX {
        return None;
    }
    if sgs == 1 {
        (sp.rows <= NG_MAX_GX).then_some(0)
    } else if sp.groups.is_multiple_of(4) && sp.rows <= NG_MAX_GX {
        Some(1)
    } else if sp.rows.is_multiple_of(4) && (sp.rows / 4) <= NG_MAX_GX {
        Some(2)
    } else if sp.rows <= NG_MAX_GX {
        Some(0)
    } else {
        None
    }
}

fn ng_source(k: &IntelNormGate) -> Source {
    if let Some(mode) = k.fast {
        let key = NgFastKey {
            groups: k.spec.groups,
            eps_bits: k.spec.eps.to_bits(),
            flags: ng_flags(k.spec) & 0xd3,
            mode,
        };
        return intel(ng_fast_source(key));
    }
    let entry = if k.sgs == 1 { NG_ENTRY_W1 } else { NG_ENTRY_W4 };
    let fixed = if k.fixed {
        ng_fixed(k.spec)
    } else {
        String::new()
    };
    intel((ng_source_text(&fixed), entry))
}

/// Zero-SLM fused Intel Xe2 grouped post-gate RMSNorm kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = NG_RULE,
    sizes = [
        self.spec.rows,
        self.spec.groups,
        self.spec.width,
        usize::from(self.spec.has_d),
    ],
    work = self.spec.elem_count(),
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = self.spec.accepts(input, form),
    emits = self.spec.emits(form),
    needs = group_needs(0, self.sgs * NG_SG_LANES),
    source = ng_source(self),
    launches = ng_launches,
    load = ng_load,
    load_key = load_key((self.spec.load_key_bits(self.sgs), self.sgs, self.fast)),
)]
struct IntelNormGate {
    spec: PostGateNorm,
    sgs: usize,
    /// Whether the text holds the spec's numbers.
    fixed: bool,
    /// The form with four arguments, if one fits.
    fast: Option<u8>,
}

/// Packs runtime feature and precision bitflags for `intel_norm_gate`.
pub(crate) fn ng_flags(spec: PostGateNorm) -> u32 {
    u32::from(spec.silu)
        | (u32::from(spec.w_bf16) << 1)
        | (u32::from(spec.has_d) << 2)
        | (u32::from(spec.d_bf16) << 3)
        | (u32::from(spec.io_bf16) << 4)
}

fn ng_shape(total_groups: usize, sgs: usize) -> Shape {
    let wgs = total_groups.div_ceil(sgs);
    let threads = sgs * NG_SG_LANES;
    if wgs <= NG_MAX_GX {
        Shape::grid((wgs, 1), threads)
    } else {
        Shape::grid((NG_MAX_GX, wgs.div_ceil(NG_MAX_GX)), threads)
    }
}

fn ng_fast_shape(sp: PostGateNorm, mode: u8) -> Shape {
    match mode {
        0 => Shape::grid((sp.groups, sp.rows), NG_SG_LANES),
        1 => Shape::grid((sp.groups / 4, sp.rows), 4 * NG_SG_LANES),
        _ => Shape::grid((sp.groups, sp.rows / 4), 4 * NG_SG_LANES),
    }
}

fn ng_launches(k: &IntelNormGate, step: &Step) -> Vec<Launch> {
    let sp = k.spec;
    if let Some(mode) = k.fast {
        let args = vec![step.read(0), step.read(1), step.read(2), step.out()];
        return vec![Launch {
            args,
            shape: ng_fast_shape(sp, mode),
        }];
    }
    let flags = ng_flags(sp);
    let (x, d, g, w) = if sp.has_d {
        (step.read(1), step.read(2), step.read(3), step.read(4))
    } else {
        (step.read(0), step.read(2), step.read(1), step.read(2))
    };
    let args = vec![
        step.read(0),
        x,
        d,
        g,
        w,
        step.out(),
        Arg::value(&sp.eps),
        Arg::count(sp.rows),
        Arg::count(sp.groups),
        Arg::count(sp.width),
        Arg::count(sp.head_dim),
        Arg::value(&flags),
    ];
    vec![Launch {
        args,
        shape: ng_shape(sp.groups_total(), k.sgs),
    }]
}

fn ng_load(k: &IntelNormGate, _: usize) -> Option<Load> {
    let sp = k.spec;
    let dim = sp.groups * sp.width;
    let elems = sp.rows * dim;
    let io_bytes = |bit: u8| {
        if (sp.io_bf16 & (1 << bit)) != 0 { 2 } else { 4 }
    };
    let wb = if sp.w_bf16 { 2 } else { 4 };
    let mut reads = vec![
        (io_bytes(0) * elems) as f64,
        (io_bytes(2) * elems) as f64,
        (wb * dim) as f64,
    ];
    if sp.has_d {
        let db = if sp.d_bf16 { 2 } else { 4 };
        reads.push((io_bytes(1) * elems) as f64);
        reads.push((db * (dim / sp.head_dim)) as f64);
    }
    let group = k.sgs * NG_SG_LANES;
    let threads = sp.groups_total().div_ceil(k.sgs) * group;
    Some(Load {
        threads,
        group,
        trips: sp.width.div_ceil(64) as f64,
        trip: Ops {
            float: 20.0,
            special: 5.0,
            ..Ops::default()
        },
        reads,
        written: (io_bytes(3) * elems) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let spec = PostGateNorm::find_io(tree, at, true)?;
    let tune = NgTune::at(&tree.knobs, plan_target(tree, spec.rows));
    if tune.on() != 1 || !gdp_fuse_allowed() {
        return None;
    }
    let raw_sgs = if spec.groups_total() <= tune.small_limit() {
        1
    } else {
        4
    };
    let fixed = tune.fixed();
    let fast = (fixed == 2).then(|| ng_fast_mode(spec, raw_sgs)).flatten();
    let kernel = IntelNormGate {
        spec,
        sgs: if fast == Some(0) { 1 } else { raw_sgs },
        fixed: fixed > 0,
        fast,
    };
    Some(vec![Draft::new(
        kernel,
        spec.read_slice().iter().copied(),
        spec.elem_count(),
    )])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_norm_gate", propose);
