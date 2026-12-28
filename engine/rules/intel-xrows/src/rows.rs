//! One matmul of 1 to 16 rows, its epilogue fused.

use tessera_device::form_bf16;
use tessera_graph::Order;
use tessera_intel_kernels::match_clamped_relu2;
use tessera_intel_linear::{accepts_epi, linear_args, rows_site};
use tessera_linear::io::{push_epi_reads, weight_x_accepts, x_accepts};
use tessera_linear::match_cuda_site;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Step, T, Tree};

use crate::one::Operands;
use crate::tile::{Entry, GUESS, INTEL_LACKS, Kind, Mat, Tile, tune};

/// One arithmetic for 1 to 16 rows, with fused epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_xrows",
    sizes = [self.m, self.mat.n, self.mat.k],
    work = self.m * self.mat.n * self.mat.k,
    guess = GUESS,
    accepts = rows_accepts,
    emits = x_accepts(self.tile.y_bf16, form),
    needs = self.tile.needs(),
    order = Order::PerConfig,
    source = self.tile.source(),
    launches = rows_launches,
    shape = self.tile.shape(&[self.mat]),
    load = rows_load,
)]
struct IntelXrows {
    m: usize,
    mat: Mat,
    mode: u32,
    /// Bits of a fused clamp, for its launch argument.
    cap_bits: Option<u32>,
    tile: Tile,
}

fn rows_accepts(k: &IntelXrows, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return accepts_epi(k.mode, k.tile.y_bf16, input, form);
    }
    weight_x_accepts(input, k.tile.x_bf16, k.mat.form, form)
}

fn rows_launches(k: &IntelXrows, step: &Step) -> Vec<Launch> {
    if k.tile.one {
        let with = Operands {
            x: step.read(0),
            more: None,
            parts: vec![[step.read(1), step.out()]],
        };
        return k.tile.launch(k.m, &[k.mat], k.cap_bits, with);
    }
    let mut args = linear_args(step, k.mode, [k.m, k.mat.n, k.mat.k]);
    args.extend(k.cap_bits.map(|bits| Arg::value(&bits)));
    vec![Launch {
        args,
        shape: k.tile.shape(&[k.mat]),
    }]
}

fn rows_load(k: &IntelXrows, _: usize) -> Option<Load> {
    let mut epi = Vec::new();
    push_epi_reads(&mut epi, k.mode, k.tile.y_bf16, k.m, k.mat.n);
    Some(k.tile.load(k.m, &[k.mat], &[k.mat.k], epi))
}

/// A launch's operands beside its geometry.
struct Fused {
    site: tessera_intel_linear::GemvSite,
    y_bf16: bool,
    mode: u32,
    epi: [Option<T>; 2],
    /// Whether the clamp's input is rounded, and its bits.
    clamp: Option<(bool, u32)>,
}

/// The matmul under a clamped squared ReLU at `at`.
fn clamped(tree: &Tree, at: T) -> Option<Fused> {
    let (mat, round, cap_bits) = match_clamped_relu2(tree, at)?;
    if tree.root(mat) || tune(tree).clamp() == 0 {
        return None;
    }
    Some(Fused {
        site: rows_site(tree, mat)?,
        y_bf16: form_bf16(tree.node(at).form)?,
        mode: 0,
        epi: [None; 2],
        clamp: Some((round, cap_bits)),
    })
}

fn plain(tree: &Tree, at: T) -> Option<Fused> {
    let (site, epi) = match_cuda_site(tree, at, rows_site)?;
    let y_bf16 = if epi.mode == 0 {
        site.y_bf16
    } else {
        epi.y_bf16
    };
    Some(Fused {
        site,
        y_bf16,
        mode: epi.mode,
        epi: [epi.other, epi.bias2],
        clamp: None,
    })
}

fn propose_intel_xrows(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let found = clamped(tree, at).or_else(|| plain(tree, at))?;
    let (site, mode) = (&found.site, found.mode);
    let kind = Kind::of(site.form.name(), site.k)?;
    let clamp = found.clamp.map(|c| c.0);
    // Other epilogues have specialized texts alone.
    let tile = if mode == 0 { Tile::new } else { Tile::fixed };
    let kernel = IntelXrows {
        m: site.m,
        mat: Mat {
            n: site.n,
            k: site.k,
            form: site.form,
        },
        mode,
        cap_bits: found.clamp.map(|c| c.1),
        tile: tile(
            &tune(tree),
            Entry::Single { clamp },
            [kind; 2],
            &[[site.n, site.k]],
            [site.x_bf16, found.y_bf16],
            site.m,
        ),
    };
    let mut reads = vec![Read::Node(site.x), Read::Node(site.w)];
    reads.extend(found.epi.into_iter().flatten().map(Read::Node));
    // Cost ties with plain rules must not split row counts.
    Some(vec![Draft::new(kernel, reads, site.m * site.n).owning()])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_xrows", propose_intel_xrows);
