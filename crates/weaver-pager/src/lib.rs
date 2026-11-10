//! Weaver pager — the memory side of the engine.
//!
//! v0.1 scope: the storage stage and the slot ring. No kernels, no model.
//! Everything here exists to satisfy one measured constraint (DESIGN.md §10):
//! a serialized read-then-copy chain runs at the harmonic mean of its stages
//! (3.9 GB/s), while a stage-decoupled ring runs at the slowest stage (6.2 GB/s
//! on this box's drive).

pub mod align;
pub mod q4;
pub mod ring;
pub mod sink;
pub mod store;
