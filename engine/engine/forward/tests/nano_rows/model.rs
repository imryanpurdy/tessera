//! Nano graphs, recipes and random weights in served forms.

use super::number;
use tessera_graph::{DType, Graph, PathSeg, trim, trim_taps_apart};
use tessera_lower::form::{BF16_FORM, FP8_FORM, Load, named};
use tessera_lower::{Backend, Compute, Pick, Pins, Recipe, Scoped, Settings, Weight};
use tessera_mem::Tensor;
use tessera_models::mistral5::{Config, Moe, mtp_tap_layer, parse_pattern, stepper_host_embed};
use tessera_models::{Stack, Steps};
use tessera_testkit::Noise;

/// Every kind of block, ending as Nano does.
const PATTERN: &str = "M*EMEM-";
/// Sequences one launch can hold by default.
pub const SLOTS: u64 = 16;
/// Stores `down` experts with a line for each input.
const LINES: &str = "lines:down";
/// Most random blocks to draw before they repeat.
const TILE: usize = 40_009;

/// One size of the model, and where it runs.
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub card: bool,
    pub small: bool,
    /// Most sequences of one launch.
    pub slots: u64,
    pub context: u64,
    pub experts: u64,
    pub vocab: u64,
}

impl Spec {
    /// Released widths, with fewer experts and tokens.
    pub fn card() -> Self {
        Self {
            card: true,
            small: false,
            slots: SLOTS,
            context: number("NANO_CONTEXT", 4096),
            experts: number("NANO_EXPERTS", 512),
            vocab: number("NANO_VOCAB", 16_384),
        }
    }

    /// Small widths the interpreter runs in seconds.
    pub fn host() -> Self {
        Self {
            card: false,
            small: true,
            slots: SLOTS,
            context: 256,
            experts: 8,
            vocab: 256,
        }
    }

    /// Released widths on the interpreter.
    pub fn wide_host() -> Self {
        Self {
            card: false,
            ..Self::card()
        }
    }

    /// Slots and rows of context.
    pub fn room(&self) -> [usize; 2] {
        [self.slots as usize, self.context as usize]
    }

    #[allow(clippy::disallowed_methods, reason = "a scratch kernel cache")]
    pub fn settings(&self) -> Settings {
        Settings {
            backend: match self.card {
                true => Pick::Gpu(Backend::Intel),
                false => Pick::Host,
            },
            // Four ranks and later runs share compiled kernels.
            kernel_cache: Some(std::env::temp_dir().join("tessera-nano-rows")),
            ..Settings::default()
        }
    }

    pub fn config(&self, tapped: bool) -> Config {
        let mut c = match self.small {
            true => Config::mistral5_small(),
            false => Config::nano(self.slots, self.context),
        };
        c.blocks = parse_pattern(PATTERN, None).expect("a valid pattern");
        let layers = c.blocks.len() as u64;
        let widths = match self.small {
            true => [128, layers, 4, 32, 128],
            false => [3072, layers, 16, 256, 4096],
        };
        let [hidden, layers, heads, head_dim, ffn] = widths;
        let sizes = [self.vocab, hidden, layers, heads, head_dim, ffn];
        c.stack = Stack::sized(sizes, self.slots, self.context);
        c.stack.steps = Steps::Masked;
        c.experts = self.experts;
        if self.small {
            // Every rank's share must hold whole 32-value blocks.
            (c.dense_ffn, c.shared_ffn, c.gdp.v_dim) = (128, 128, 32);
        }
        if tapped {
            c.stack.taps = vec![mtp_tap_layer(&c)];
        }
        c
    }

    /// The step graph, reading host embeddings as the server does.
    pub fn graph(&self, tapped: bool) -> Graph {
        let whole = stepper_host_embed::<Moe>(&self.config(tapped));
        trim(&whole, 0).expect("a step entry")
    }

    /// The drafting graph whose taps read copies of picked rows.
    pub fn apart(&self) -> Graph {
        let whole = stepper_host_embed::<Moe>(&self.config(true));
        trim_taps_apart(&whole, 0).expect("a step entry")
    }

    /// The server's forms, sums and pages, under `knobs`.
    pub fn recipe(&self, g: &Graph, knobs: &str) -> Recipe {
        let mut pins = Pins::all(BF16_FORM);
        let lines = knobs.split(',').any(|k| k.trim() == LINES);
        for at in 0..g.weights.len() {
            let (path, mut form) = (PathSeg::dotted(&g.weights[at].path), self.form(g, at));
            if lines && form.name() == "mxfp4" && path.ends_with(".down") {
                form = named("mxfp4_lines").expect("a registered form");
            }
            if form.name() != "bf16" {
                pins = pins.pin(&path, form);
            }
        }
        let mut r = Recipe {
            pins: pins.activations(BF16_FORM).kept(FP8_FORM),
            compute: Compute::Bf16,
            ..Recipe::default()
        };
        r.share_kept((self.slots * self.context) as usize);
        r.shape.parse("intel_picked_mxfp4:on=0").expect("a knob");
        for knob in knobs.split(',').map(str::trim).filter(|k| !k.is_empty()) {
            match knob.strip_prefix("bar:") {
                Some(rule) => r.scoped.push(barred(rule)),
                None if knob == LINES => {}
                None => r.shape.parse(knob).expect("a knob"),
            }
        }
        r.settle();
        r
    }

    /// The form the server loads weight `at` in.
    fn form(&self, g: &Graph, at: usize) -> &'static dyn Load {
        let (path, shape) = (PathSeg::dotted(&g.weights[at].path), shape(g, at));
        let least = if self.small { 32 } else { 256 };
        let name = match shape[..] {
            [_, _, _] => "mxfp4",
            [_, _] if path.contains("router") => "bf16",
            [r, c] if r % 16 == 0 && c % 32 == 0 && c >= least => "mxfp8",
            _ => "bf16",
        };
        named(name).expect("a registered form")
    }

    /// The output head's weights.
    pub fn head(&self) -> Weight {
        let g = self.graph(false);
        let rows = |&at: &usize| shape(&g, at)[0] as u64;
        let at = (0..g.weights.len()).find(|at| rows(at) == self.vocab);
        self.weight(&g, at.expect("a row per token"))
    }

    /// Random values that keep activations near one.
    pub fn weight(&self, g: &Graph, at: usize) -> Weight {
        let (path, shape) = (PathSeg::dotted(&g.weights[at].path), shape(g, at));
        let form = self.form(g, at);
        let mut noise = Noise(0x9e37_79b9 ^ (at as u64 * 1_000_003));
        let count: usize = shape.iter().product();
        let inputs = *shape.last().expect("an axis") as f32;
        if form.name() == "bf16" {
            let (offset, gain) = spread(&path, inputs);
            let draw = |_| DType::Bf16.round(offset + gain * noise.draw());
            return Weight::Floats(Tensor::f32(shape, (0..count).map(draw).collect()));
        }
        // Root mean squares of the drawn e2m1 and e4m3 codes.
        let rms = if form.name() == "mxfp4" { 2.93 } else { 76.6 };
        let power = (1.0 / (inputs.sqrt() * rms)).log2().round() as i32;
        let blocks = count / 32;
        let tile = tile(form, power, blocks.min(TILE), &mut noise);
        let mut out = repeated(&tile, form.bytes(32), blocks);
        own_starts(form, &mut out, inputs as usize / 32, &mut noise);
        Weight::Packed(form, out)
    }
}

/// A recipe part that never picks `rule`.
fn barred(rule: &str) -> Scoped {
    Scoped {
        at: "*".into(),
        favor: None,
        barred: vec![rule.into()],
        pick: None,
        compute: None,
    }
}

/// Weight `at`'s fixed shape.
pub fn shape(g: &Graph, at: usize) -> Vec<usize> {
    let size = |d: &tessera_graph::DimExpr| d.value(&g.dims, &|_| None);
    let axes = g.weights[at].ty.shape.0.iter();
    axes.map(|d| size(d).expect("a fixed axis") as usize)
        .collect()
}

/// Offset and gain of a small float weight.
fn spread(path: &str, inputs: f32) -> (f32, f32) {
    let has = |part: &str| path.contains(part);
    match () {
        () if has("bias") && !has("dt_bias") => (0.0, 0.05),
        () if has("norm") => (1.0, 0.1),
        () if has("a_log") => (0.0, 0.5),
        () if has("dt_bias") => (-3.0, 1.0),
        () if has("logit") => (0.5, 1.0),
        () if inputs < 32.0 => (0.2, 0.3),
        () => (0.0, 1.7 / inputs.sqrt()),
    }
}

/// Random blocks, each a scale byte then its codes.
fn tile(form: &'static dyn Load, power: i32, blocks: usize, noise: &mut Noise) -> Vec<u8> {
    let block = form.bytes(32);
    let mut out = vec![0; blocks * block];
    for one in out.chunks_exact_mut(block) {
        let lift = (noise.word() % 3) as i32 - 1;
        one[0] = (127 + power + lift) as u8;
        draw_codes(form, &mut one[1..], noise);
    }
    out
}

/// New first codes in each row, so no two tie.
fn own_starts(form: &'static dyn Load, out: &mut [u8], row: usize, noise: &mut Noise) {
    let block = form.bytes(32);
    for one in out.chunks_exact_mut(row * block) {
        draw_codes(form, &mut one[1..block], noise);
    }
}

/// Fills one block's codes at random.
fn draw_codes(form: &'static dyn Load, codes: &mut [u8], noise: &mut Noise) {
    let narrow = form.name() == "mxfp4";
    for four in codes.as_chunks_mut::<4>().0 {
        let word = noise.word().to_le_bytes();
        *four = word.map(|b| if narrow { b } else { finite(b) });
    }
}

/// An e4m3 code of magnitude 1 to 240.
fn finite(bits: u8) -> u8 {
    let exponent = 7 + ((bits >> 3) & 7);
    (bits & 0x80) | (exponent << 3) | (bits & 7)
}

/// `blocks` blocks cut from `tile` at shifting places.
fn repeated(tile: &[u8], block: usize, blocks: usize) -> Vec<u8> {
    let held = tile.len() / block;
    let mut out = Vec::with_capacity(blocks * block);
    let mut at = 0;
    while out.len() < blocks * block {
        let left = blocks - out.len() / block;
        let run = left.min(held - at);
        out.extend_from_slice(&tile[at * block..(at + run) * block]);
        at = (at + run + 7919) % held;
    }
    out
}

/// Token `token`'s host embedding row.
pub fn embedding(token: u32, hidden: usize) -> Vec<f32> {
    let mut noise = Noise(0x51_7c_c1 ^ (u64::from(token) * 0x1_0001_0001));
    let draw = |_| DType::Bf16.round(1.7 * noise.draw());
    (0..hidden).map(draw).collect()
}
