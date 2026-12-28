//! Graph passes: tensor and expert parallel splits, owned rows.

mod own;
#[cfg(test)]
mod own_test;
mod shard;
#[cfg(test)]
mod shard_test;

pub use own::{
    OwnOpts, Shared, Unshard, has_owned_router, own_rows, own_rows_attn, own_rows_attn_with,
    own_rows_opts, set_own_sketch,
};
pub use shard::coalesce::heads::{entry_weights, own_columns, whole_prefixes};
pub use shard::{
    DEFAULT_MIN_GATHER_ELEMS, MoeShard, Sharded, Shares, Whole, adopt_split, coalesce_moe_sums,
    shard, shard_aligned, shard_mode, shard_with,
};
