//! The block library (`docs/design/unified-engine.md`): one implementation of
//! each block, shared by every engine that runs it.

pub(crate) mod conv;
pub(crate) mod depth;
pub mod hyper;
pub mod ple;
pub mod qsa;
pub(crate) mod relattn;
