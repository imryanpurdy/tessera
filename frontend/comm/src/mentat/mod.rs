//! Native wire client, agent, claims, and cluster planners for mentatd.

pub(crate) mod agent;
pub(crate) mod agree;
pub(crate) mod claim;
pub(crate) mod elect;
pub(crate) mod rails;
pub(crate) mod ring;
pub(crate) mod wire;

#[cfg(test)]
mod plan_test;
#[cfg(test)]
mod wire_test;
