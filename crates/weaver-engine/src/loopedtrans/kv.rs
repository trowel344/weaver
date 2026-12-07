//! The shared pieces the loader and the pager's tests reach by their old names.

pub(crate) use crate::attn::ring::{kv_row_bytes, KvRing};
#[cfg(test)]
pub(crate) use crate::attn::ring::{kv_q4_pack, kv_q4_row_bytes, kv_q4_unpack, kv_q8_pack, kv_q8_unpack};
