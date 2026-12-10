//! Native wire client, agent, and claim links for mentatd.

pub(crate) mod agent;
pub(crate) mod claim;
pub(crate) mod wire;

#[cfg(test)]
mod wire_test;
