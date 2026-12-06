//! Where an expert's weights come from.
//!
//! The engine never touches a file for expert weights directly; it asks an
//! [`ExpertSource`]. That is what lets the same forward pass run against
//! resident weights (correctness) or an `O_DIRECT` container with a slot cache
//! (the actual product), and what makes the parity test — a paged source and a
//! resident one serving the same layer, compared value for value — meaningful.
//!
//! Packed layout per expert: `gate[inter*hidden] ++ up[inter*hidden] ++
//! down[hidden*inter]`, row-major, f32. One blob per expert, so a miss is one
//! `pread` of a known size (DESIGN.md M1).
//!
//! # The submodules
//!
//! * `layout` — the size of one packed expert, and the stride a container
//!   stores it at. Two numbers, deliberately kept apart: `O_DIRECT` needs the
//!   second one block-aligned.
//! * `stats` — what the pager counts. Hits, RAM hits, drive reads, time spent
//!   blocked, and the read-ahead oracle's own hit rate.
//! * `source` — the [`ExpertSource`] trait and the three sources that implement
//!   it: no experts at all, every expert in RAM, experts on disk.
//! * `q4` — one expert at 4 bits, in host memory or in a device slot.
//! * `paged` — the pager that makes the product path work: the slot cache, the
//!   reader pool, the host-RAM tier, and the next-layer read-ahead.
//! * `container` — writing experts back out, as f32 or as a 4-bit container.
//!
//! Everything the module used to expose is re-exported here, so
//! `weaver_engine::expert::Q4Paged` and its neighbours still resolve at the
//! same paths.

mod container;
#[cfg(test)]
mod fixtures;
mod layout;
pub mod native;
mod paged;
mod q4;
mod source;
mod stats;

pub use container::{write_container, write_q4_container};
pub use layout::{blob_bytes, packed_bytes};  pub use paged::{Pending, Q4Paged, reader_io_ns};
pub use q4::{Q4Expert, Q4Mat};
pub use source::{ExpertSource, ExpertWeights, NoExperts, PagedExperts, ResidentExperts, ShardExperts};
pub use stats::PagingStats;
