//! Parallel expert bucketer contract for grouped MXFP4 prefill.

use tessera_device::f32_only;
use tessera_graph::Order;
use tessera_lower::{Draft, Kernel, Launch, Load, Read, Shape, Step, T, load_key};

use crate::{GUESS, group_needs, intel};

/// Work-group thread count for the expert grouper kernel.
pub(crate) const GROUP_THREADS: usize = 1024;

/// Shared local memory bytes used by the expert grouper.
pub(crate) const GROUP_SLM: usize = 12_288;

/// Most groups, one for each core.
const GROUP_MOST: usize = 32;

/// Buckets one group writes, the kernel's lanes.
const GROUP_OWN: usize = 16;

/// Most buckets the kernel counts.
const GROUP_BUCKETS: usize = 2048;

/// OpenCL entry name for the expert grouper kernel.
pub(crate) const GROUP_ENTRY: &str = "intel_mxfp4_group";

/// OpenCL source for the expert grouper kernel.
pub(crate) const GROUP_KERNEL: &str = include_str!("group.kernel");

/// Upper bound on emitted tiles for one grouping pass.
pub(crate) fn max_tiles(rows: usize, count: usize, bm: usize) -> Option<usize> {
    if rows == 0 || bm == 0 {
        return None;
    }
    let buckets = count.checked_add(1)?;
    Some(rows.min((rows / bm).checked_add(buckets)?))
}

/// Total `u32` words required in the grouping metadata buffer.
pub(crate) fn meta_len(rows: usize, count: usize, bm: usize) -> Option<usize> {
    let mt = max_tiles(rows, count, bm)?;
    1usize.checked_add(mt.checked_mul(3)?)?.checked_add(rows)
}

/// Expert row bucketer emitting tiles and stable row order.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = GROUP_ENTRY,
    sizes = [self.rows, self.count, self.bm],
    work = self.rows.saturating_add(self.count),
    guess = GUESS,
    emits = f32_only,
    accepts = input == 0 && form.name() == "u32",
    needs = group_needs(GROUP_SLM, GROUP_THREADS),
    order = Order::PerConfig,
    source = intel((GROUP_KERNEL, GROUP_ENTRY)),
    launches = group_launches,
    shape = group_shape(self),
    load = group_load,
    load_key = load_key((self.rows, self.count, self.first, self.bm)),
    shared,
)]
pub(crate) struct Mx4Group {
    pub(crate) rows: usize,
    pub(crate) count: usize,
    pub(crate) first: usize,
    pub(crate) bm: usize,
    pub(crate) max_t: usize,
}

/// Work-groups that share the buckets of `count` experts.
pub(crate) fn group_groups(count: usize) -> usize {
    (count / GROUP_OWN + 1).min(GROUP_MOST)
}

fn group_shape(k: &Mx4Group) -> Shape {
    Shape::grid((group_groups(k.count), 1), GROUP_THREADS)
}

fn group_launches(k: &Mx4Group, step: &Step) -> Vec<Launch> {
    let counts = [k.rows, k.count, k.first, k.bm, k.max_t];
    vec![Launch::plain(step, &counts, group_shape(k))]
}

fn group_load(k: &Mx4Group, _: usize) -> Option<Load> {
    let words = meta_len(k.rows, k.count, k.bm)?;
    let groups = group_groups(k.count);
    Some(Load {
        threads: groups * GROUP_THREADS,
        group: GROUP_THREADS,
        trips: k.rows.div_ceil(GROUP_THREADS).max(1) as f64,
        reads: vec![(4 * k.rows * groups) as f64],
        written: (4 * words) as f64,
        flight: 64.0,
        group_bytes: GROUP_SLM as f64,
        ..Load::default()
    })
}

/// Builds the grouper draft, returning `(draft, max_tiles, meta_len)`.
pub(crate) fn group_draft(
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
    ids: T,
) -> Option<(Draft, usize, usize)> {
    let max_t = max_tiles(rows, count, bm)?;
    let words = meta_len(rows, count, bm)?;
    let rows_end = rows.checked_add(GROUP_THREADS)?;
    if !bm.is_power_of_two() || count >= GROUP_BUCKETS {
        return None;
    }
    for v in [rows_end, first, bm, max_t, words] {
        u32::try_from(v).ok()?;
    }
    let kernel = Mx4Group {
        rows,
        count,
        first,
        bm,
        max_t,
    };
    let draft = Draft::new(kernel, [Read::Node(ids)], words);
    Some((draft, max_t, words))
}
