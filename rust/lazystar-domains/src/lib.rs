//! Domains for the [`lazystar`] engine.
//!
//! | Module | Domain | State |
//! |---|---|---|
//! | [`arm`] | N-link planar robot arm | `[u16; D]` joint indices |
//! | [`spacetime`] + [`grid2d`] | AGV fleet on a warehouse grid | `(cell, t)` |
//! | [`spacetime`] + [`voxel3d`] | drone swarm in a voxel volume | `(cell, t)` |
//! | [`spatial::StaticPath`] | single robot, no time | `cell` |
//!
//! The space-time layer is generic over [`spatial::SpatialGraph`], so the AGV
//! and drone domains share one implementation. Multi-agent planning is in
//! [`mapf`].
#![forbid(unsafe_code)]

pub mod arm;
pub mod fleet;
pub mod grid2d;
pub mod mapf;
pub mod sipp;
pub mod smooth;
pub mod spacetime;
pub mod spatial;
pub mod voxel3d;
